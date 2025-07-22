"""Run one model per process for independent high-water memory measurements."""
import argparse
import csv
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns
import numpy as np
from report import save


def peak_mib():
    if sys.platform == 'win32':
        import ctypes as c
        from ctypes import wintypes as w
        class Memory(c.Structure):
            _fields_ = [('cb',w.DWORD),('faults',w.DWORD)] + [('size'+str(i),c.c_size_t) for i in range(8)]
        info = Memory()
        info.cb = c.sizeof(info)
        handle = c.windll.kernel32.GetCurrentProcess
        handle.restype = w.HANDLE
        get = c.windll.psapi.GetProcessMemoryInfo
        get.argtypes = [w.HANDLE,c.POINTER(Memory),w.DWORD]
        if not get(handle(),c.byref(info),info.cb):
            raise OSError('Unable to obtain working set')
        return info.size0 / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform=='darwin' else 1024)


def stripes(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(.5,.22,(n,32,32)).astype('float32')
    y = np.arange(n)%2
    for j, label in enumerate(y):
        k = rng.integers(12,20)
        if label:
            x[j,:,k:k+2] += .35
        else:
            x[j,k:k+2,:] += .35
    return x.clip(0,1), y


def downsample(images, size):
    block = 32//size
    return images.reshape(-1,size,block,size,block).mean((2,4)).reshape(-1,size*size)


def image_data(manifest):
    from PIL import Image
    sets = {'train':[], 'test':[]}
    seen = set()
    with manifest.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            label = int(row['label'])
            if row['split'] not in sets or label not in {0,1}:
                raise ValueError('Use train or test and binary labels')
            with Image.open(manifest.parent/row['path']) as img:
                gray = np.asarray(img.convert('L').resize((32,32)),dtype='float32')/255
            if gray.tobytes() in seen:
                raise ValueError('Duplicate image content')
            seen.add(gray.tobytes())
            sets[row['split']].append((gray,label))
    for rows in sets.values():
        if {y for _,y in rows} != {0,1}:
            raise ValueError('Both train and test require labels 0 and 1')
    return [(np.stack([x for x,_ in rows]),np.array([y for _,y in rows])) for rows in sets.values()]


def demo(size, out, dataset=None):
    if dataset:
        (train, y), (test, labels) = image_data(dataset)
    else:
        train, y = stripes(80, 19)
        test, labels = stripes(64,27)
    feats = downsample(train,size)
    centers = np.stack([feats[y==label].mean(0) for label in (0,1)])
    path = out/f'centroids_{size}.npy'
    np.save(path, centers)
    data = downsample(test,size)
    def predict(sample):
        return int(np.argmin(np.square(sample-centers).sum(1)))
    return path, data, labels, predict


def convert(x, inp):
    dtype = inp['dtype']
    if np.issubdtype(dtype, np.integer):
        scale, zero = inp['quantization']
        if scale <= 0:
            raise ValueError('Require positive per-tensor quantization scale')
        limits = np.iinfo(dtype)
        x = np.clip(np.rint(x/scale+zero),limits.min,limits.max)
    return x.astype(dtype)


def tflite(path, manifest, norm, threads):
    import cv2
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    engine = Interpreter(model_path=str(path),num_threads=threads)
    engine.allocate_tensors()
    inp, = engine.get_input_details()
    out, = engine.get_output_details()
    b,h,w,c = inp['shape']
    if b!=1 or c not in (1,3) or len(out['shape'])!=2 or out['shape'][0]!=1 or out['shape'][1]<2:
        raise ValueError('Expected NHWC input [1,H,W,1 or 3] and [1,classes] output')
    data, labels = [], []
    with manifest.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            x = cv2.imread(str(manifest.parent/row['path']))
            if x is None:
                raise ValueError('Missing or unreadable input')
            x = cv2.resize(x,(int(w),int(h)),interpolation=cv2.INTER_AREA)
            x = cv2.cvtColor(x,cv2.COLOR_BGR2RGB) if c==3 else cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)[...,None]
            x = x.astype('float32')
            if norm == 'unit':
                x /= 255
            elif norm == 'signed':
                x = x/127.5-1
            label = int(row['label'])
            if not 0 <= label < out['shape'][1]:
                raise ValueError('Label outside class range')
            data.append(convert(x[None],inp))
            labels.append(label)
    def predict(x):
        engine.set_tensor(inp['index'],x)
        engine.invoke()
        return int(engine.get_tensor(out['index'])[0].argmax())
    return path, data, np.array(labels), predict


def measure(path, samples, labels, predict, repeats, warmup):
    if len(samples)==0 or repeats<1 or warmup<0:
        raise ValueError('Need images, positive repeats and nonnegative warmup')
    for j in range(warmup):
        predict(samples[j%len(samples)])
    times, guesses = [], []
    for i in range(repeats):
        for sample in samples:
            start = perf_counter_ns()
            pred = predict(sample)
            times.append((perf_counter_ns()-start)/1e6)
            if i==0:
                guesses.append(pred)
    return dict(model=path.name, model_bytes=path.stat().st_size, images=len(samples),
                measured_calls=len(times), accuracy=float(np.mean(guesses==labels)),
                median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                mean_ms=float(np.mean(times)), process_peak_mib=round(peak_mib(),3))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--models',type=Path,nargs='+')
    p.add_argument('--manifest',type=Path)
    p.add_argument('--dataset',type=Path)
    p.add_argument('--norm',choices=['unit','signed','raw'],default='unit')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--warmup',type=int,default=10)
    p.add_argument('--out',type=Path,default=Path('outputs'))
    p.add_argument('--worker',type=int,help=argparse.SUPPRESS)
    a = p.parse_args()
    if (a.dataset and a.models) or bool(a.models)!=bool(a.manifest) or a.threads<1:
        p.error('Supply models and manifest together, and at least one thread')
    a.out.mkdir(exist_ok=True, parents=True)
    sizes = [4,16,32]
    if a.worker is not None:
        spec = tflite(a.models[a.worker],a.manifest,a.norm,a.threads) if a.models else demo(sizes[a.worker],a.out,a.dataset)
        print(json.dumps(measure(*spec,a.repeats,a.warmup)))
    else:
        results = []
        for j in range(len(a.models or sizes)):
            cmd = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],'--worker',str(j)]
            results.append(json.loads(subprocess.check_output(cmd,text=True).strip().splitlines()[-1]))
        save(a.out,dict(platform=platform.system()+' '+platform.machine(),python=platform.python_version(),
                        backend='TFLite' if a.models else ('NumPy image dataset' if a.dataset else 'NumPy synthetic stripes'),warmup=a.warmup,
                        threads=a.threads if a.models else None,norm=a.norm if a.models else None,results=results))
        with (a.out/'benchmark.csv').open('w',newline='',encoding='utf8') as f:
            writer = csv.DictWriter(f,fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        with (a.out/'tradeoffs.csv').open('w',newline='',encoding='utf8') as f:
            writer=csv.writer(f)
            writer.writerow(['model','pareto_efficient','dominated_by'])
            for row in results:
                def costs(r):
                    return (-r['accuracy'],r['p95_ms'],r['process_peak_mib'],r['model_bytes'])
                better=[other['model'] for other in results if costs(other)!=costs(row) and
                        all(x<=y for x,y in zip(costs(other),costs(row)))]
                writer.writerow([row['model'],not better,' | '.join(better)])
