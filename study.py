"""Reproducible reference experiment. The model files are pinned by SHA-256."""
import base64
import csv
import functools
import io
import json
import os
import re
import secrets
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import app
from fetch_assets import ASSETS, FILES

INFO = {'action': 'Start benchmark',
 'dataset': 'UCI Digits',
 'desc': 'Profile two exits from the same network on this server.',
 'ink': '#1758a0',
 'label': '',
 'max': 120,
 'min': 5,
 'model': 'SqueezeNet 1.1',
 'parameter': 'Timed inferences',
 'query': '',
 'step': 5,
 'symbol': 'pulse',
 'task': 'edge',
 'tint': '#e0efff',
 'title': 'CPU performance',
 'value': 25}
N = app.PROJECT


def ready():
    return all((ASSETS/k).is_file() for k in FILES)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def create_session(data):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    return ort.InferenceSession(data, sess_options=opts, providers=["CPUExecutionProvider"])


def execute(root, body):
    query = body.get("query", INFO["query"])
    if not isinstance(query, str) or len(query)>1200:
        raise ValueError("Invalid prompt")
    slider = float(body.get("value", INFO["value"]))
    if not INFO["min"] <= slider <= INFO["max"]:
        raise ValueError("Parameter outside bounds")
    key = time.strftime("%Y%m%d%H%M%S")+"-"+secrets.token_hex(6)
    folder = root/key
    target = folder/"result"
    target.mkdir(parents=True)
    start = time.perf_counter()
    report = experiment(query.strip(), slider, target)
    report.update(source=INFO["dataset"], model=INFO["model"], parameter=slider, query=query,
                  elapsed_ms=round(1000*(time.perf_counter()-start)), assets={k:v[1] for k,v in FILES.items()})
    app.write(target/"report.json",report)
    with (target/"results.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        for row in [report["columns"], *report["rows"]]:
            writer.writerow(["'"+v if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")) else v for v in row])
    meta=dict(project=N,id=key,created=time.strftime("%Y-%m-%d %H:%M:%S"),kind="study")
    result=dict(**meta,report=report,files=sorted(x.name for x in target.iterdir()))
    app.write(folder/"record.json",meta)
    app.write(folder/"study.json",result)
    return result


import onnx
from PIL import Image


@functools.lru_cache(maxsize=2)
def backbone(depth):
    model = onnx.load(str(ASSETS/"squeeze.onnx"))
    out = "squeezenet0_concat"+str(depth)
    end = next(i for i,n in enumerate(model.graph.node) if out in n.output)
    del model.graph.node[end+1:]
    del model.graph.output[:]
    model.graph.output.append(onnx.helper.make_tensor_value_info(out,onnx.TensorProto.FLOAT,[1,None,None,None]))
    keep={k for node in model.graph.node for k in node.input}
    inputs=[v for v in model.graph.input if v.name in keep]
    del model.graph.input[:]
    model.graph.input.extend(inputs)
    weights=[t for t in model.graph.initializer if t.name in keep]
    del model.graph.initializer[:]
    model.graph.initializer.extend(weights)
    data=model.SerializeToString()
    return create_session(data),len(data)


def extract(image, depth=7):
    session,_=backbone(depth)
    inp=session.get_inputs()[0]
    im=Image.fromarray(image).convert("RGB").resize((inp.shape[3],inp.shape[2]),Image.Resampling.BILINEAR)
    x=(np.asarray(im)/255.-[.485,.456,.406])/[.229,.224,.225]
    start=time.perf_counter_ns()
    features=session.run(None,{inp.name:x.transpose(2,0,1)[None].astype(np.float32)})[0][0]
    return features,(time.perf_counter_ns()-start)/1e6


def picture(im):
    buf=io.BytesIO()
    im.resize((144,144)).save(buf,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")


def sample():
    data=np.loadtxt(ASSETS/"digits.csv.gz",delimiter=",",dtype=int)
    y=data[:,-1]
    # Interleave classes. Keep disjoint ranges for prototypes and evaluation.
    indices=np.array([np.where(y==k)[0][:10] for k in range(10)]).T.flatten()
    return (data[indices,:-1].reshape(-1,8,8)*255/16).astype(np.uint8),y[indices]


def predict(images,y,depth):
    z=unit(np.stack([extract(im,depth)[0].mean((1,2)) for im in images]))
    proto=unit(np.stack([z[:60][y[:60]==i].mean(0) for i in range(10)]))
    return z[60:]@proto.T


def experiment(query, slider, target):
    import platform
    images,y=sample()
    rows=[]
    for depth in (3,7):
        sim=predict(images,y,depth)
        latency=[extract(images[i%len(images)],depth)[1] for i in range(int(slider))]
        _,size=backbone(depth)
        rows.append([f"Fire {depth+2}",round(size/1e6,3),round(float(np.median(latency)),3),
                     round(float(np.percentile(latency,95)),3),f"{(sim.argmax(1)==y[60:]).mean():.1%}"])
    return dict(metrics={"Trials":int(slider),"Threads":2,"System":platform.machine()},rows=rows,
                columns=["Exit","Graph MB","p50 ms","p95 ms","Accuracy"],chart=[r[3] for r in rows],
                caption="95th percentile latency in milliseconds",
                note="Comparison of two SqueezeNet truncation depths on this server CPU after 100 warm-up examples. Excludes image resize and prototype lookup. Evaluate on your target device before deployment.")
