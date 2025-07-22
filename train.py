"""Exercise optional ML stacks with small local training fixtures and no downloaded weights."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs'/'backends'


def evaluate(*args):
    subprocess.run([sys.executable,str(ROOT/'main.py'),'--out',str(OUT/'evaluation'),*map(str,args)],cwd=ROOT,check=True)
    return json.loads((OUT/'evaluation'/'report.json').read_text(encoding='utf8'))


def tensorflow_suite():
    import tensorflow as tf
    import numpy as np
    from PIL import Image
    tf.keras.utils.set_random_seed(7)
    # Train a classifier on noisy horizontal and vertical bars and export two TFLite variants.
    rng=np.random.default_rng(17)
    x=rng.uniform(0,.22,(160,32,32,1)).astype('float32')
    y=np.arange(len(x))%2
    for j,label in enumerate(y):
        pos=rng.integers(10,21)
        if label:
            x[j,:,pos:pos+3,0]+=.7
        else:
            x[j,pos:pos+3,:,0]+=.7
    layers=tf.keras.layers
    model=tf.keras.Sequential([layers.Input((32,32,1)),layers.Conv2D(12,3,activation='relu'),
         layers.MaxPooling2D(),layers.Flatten(),layers.Dense(2,activation='softmax')])
    model.compile(optimizer='adam',loss='sparse_categorical_crossentropy')
    model.fit(x[:128],y[:128],epochs=5,batch_size=16,verbose=0)
    manifest=OUT/'eval.csv'
    with manifest.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['path','label'])
        for i in range(128,160):
            file=OUT/f'bar{i}.png'
            Image.fromarray((255*x[i,:,:,0]).astype('uint8')).save(file)
            writer.writerow([file.name,int(y[i])])
    models=[]
    for name in ('float','dynamic'):
        converter=tf.lite.TFLiteConverter.from_keras_model(model)
        if name=='dynamic':
            converter.optimizations=[tf.lite.Optimize.DEFAULT]
        file=OUT/(name+'.tflite')
        file.write_bytes(converter.convert())
        models.append(file)
    result=evaluate('--models',*models,'--manifest',manifest)
    assert len(result['results'])==2



if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    tensorflow_suite()
