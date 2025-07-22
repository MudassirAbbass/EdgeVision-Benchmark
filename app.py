"""Local, single-user experiment studio. All runs execute fixed Python entry points."""
import argparse
import base64
import csv
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'outputs' / 'runs'
PROJECT = 8
ARTIFACTS = ['benchmark.csv', 'centroids_16.npy', 'centroids_32.npy', 'centroids_4.npy', 'report.json', 'run.json', 'tradeoffs.csv']
LOCK = threading.Lock()


def read(path):
    return path.read_text(encoding='utf-8-sig')


def load(path):
    return json.loads(read(path))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


def configuration():
    return {'repeats':5,'warmup':10, 'manifest':''}


def checked_name(name):
    if not re.fullmatch(r'[\w][\w .()-]{0,100}\.(?:png|jpe?g|txt|md|docx|pdf)',name,re.I):
        raise ValueError('Use simple filenames without folders, for example sample01.png')
    if name.split('.')[0].strip().upper() in {'CON','NUL','PRN','AUX'} or re.match(r'^(com|lpt)\d\.',name,re.I):
        raise ValueError('Reserved filename')
    return name


def upload(folder, entries, images=False):
    folder.mkdir(parents=True,exist_ok=True)
    for file in entries:
        target=folder/checked_name(file['name'])
        if target.exists():
            raise ValueError('Duplicate file name')
        blob=base64.b64decode(file['data'],validate=True)
        if images:
            from PIL import Image
            from io import BytesIO
            if target.suffix.lower() not in ['.png','.jpg','.jpeg']:
                raise ValueError('Only JPEG and PNG images supported')
            with Image.open(BytesIO(blob)) as im:
                if im.format not in ['PNG','JPEG'] or im.width*im.height>16000000:
                    raise ValueError('Use PNG or JPEG images under 16 megapixels')
                im.verify()
        elif target.suffix.lower() not in ['.pdf','.docx','.txt','.md']:
            raise ValueError('Unsupported document format')
        target.write_bytes(blob)


def number(v,low,high,kind=int):
    value=kind(v)
    if not low<=value<=high:
        raise ValueError(f'Expected a value between {low} and {high}')
    return str(value)


def prepare(n, arg, cwd):
    args = []
    images = arg.get('images', [])
    if images or arg['manifest'].strip():
        if not images or not arg['manifest'].strip():
            raise ValueError('Supply both the manifest and images')
        upload(cwd / 'images', images, True)
        manifest = cwd / 'images' / 'manifest.csv'
        manifest.write_text(arg['manifest'].strip(), encoding='utf8')
        with manifest.open(encoding='utf8', newline='') as f:
            rows = list(csv.DictReader(f))
        if not rows or any((checked_name(r['path']) not in {i['name'] for i in images} for r in rows)):
            raise ValueError('Manifest must use exact uploaded filenames')
        args += ['--dataset', str(manifest)]
    args += ['--repeats', number(arg['repeats'], 1, 100), '--warmup', number(arg['warmup'], 0, 100)]
    return args


def invoke(n,cwd,args):
    proc=subprocess.run([sys.executable,str(ROOT/'main.py'),'--out',str(cwd/'result'),*args],
        cwd=cwd,capture_output=True,encoding='utf8',timeout=1800,env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1'))
    if proc.returncode:
        raise ValueError((proc.stderr.strip() or 'Run failed').splitlines()[-1][:400])


def directory(key):
    if not re.fullmatch(r'\d{14}-[0-9a-f]{12}',key):
        raise ValueError('Invalid run')
    return RUNS/key


def describe(cwd):
    meta=load(cwd/'record.json')
    folder=cwd/'result'
    data=load(folder/'report.json')
    files=sorted(p.name for p in folder.iterdir() if p.name in ARTIFACTS)
    return dict(**meta,report=data,files=files)


def execute(n,arg):
    key=time.strftime('%Y%m%d%H%M%S')+'-'+secrets.token_hex(6)
    cwd=directory(key)
    cwd.mkdir(parents=True)
    args=prepare(n,arg,cwd)
    invoke(n,cwd,args)
    write(cwd/'result/run.json',dict(project=PROJECT, created=time.strftime('%Y-%m-%d %H:%M:%S'),
        arguments=[str(a).replace(str(cwd),'.') for a in args],python=sys.version.split()[0]))
    record=dict(project=n,id=key,created=time.strftime('%Y-%m-%d %H:%M:%S'))
    write(cwd/'record.json',record)
    return describe(cwd)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def send(self,data,mime='application/json',code=200,name=None):
        if not isinstance(data,bytes):
            data=json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        if name:
            self.send_header('Content-Disposition',f'attachment; filename="{name}"')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def valid(self):
        host='127.0.0.1:'+str(self.server.server_port)
        return self.headers.get('Host')==host and self.headers.get('Origin','http://'+host)=='http://'+host

    def do_GET(self):
        if not self.valid():
            return self.send({},code=403)
        path=urlsplit(self.path).path
        try:
            if path in ('/','/studio.js','/studio.css'):
                file=ROOT/('studio.html' if path=='/' else path[1:])
                return self.send(file.read_bytes(),{'.html':'text/html','.js':'text/javascript','.css':'text/css'}[file.suffix]+'; charset=utf-8')
            if path=='/config':
                return self.send(dict(defaults=configuration(),sample=load(ROOT/'example-results/report.json'),history=[load(p) for p in sorted(RUNS.glob('*/record.json'),reverse=True)[:80]]))
            if path.startswith('/run/'):
                return self.send(describe(directory(path[5:])))
            if path.startswith('/file/'):
                _,_,key,name=path.split('/')
                cwd=directory(key)
                if name in ARTIFACTS:
                    return self.send((cwd/'result'/name).read_bytes(),'application/octet-stream',name=name)
        except (ValueError,OSError,KeyError,IndexError):
            pass
        self.send({},code=404)

    def do_POST(self):
        if not self.valid() or self.headers.get('Content-Type')!='application/json' or self.headers.get('X-Studio')!='local':
            return self.send({},code=403)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=48*1024*1024:
                raise ValueError('Limit combined uploads to 32 MB')
            body=json.loads(self.rfile.read(size))
            with LOCK:
                if self.path=='/run':
                    project=int(body['project'])
                    if project != PROJECT:
                        raise ValueError('Unknown project')
                    result=execute(project,body['inputs'])
                else:
                    return self.send({},code=404)
            self.send(result)
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,OSError,subprocess.TimeoutExpired) as err:
            self.send({'error':str(err)[:500]},code=400)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=0)
    parser.add_argument('--no-browser',action='store_true')
    opts=parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',opts.port), Handler) as http:
        url='http://127.0.0.1:'+str(http.server_port)+'/'
        print('EdgeVision-Benchmark running at',url,'\nPress Ctrl+C to exit.',flush=True)
        if not opts.no_browser:
            webbrowser.open(url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
