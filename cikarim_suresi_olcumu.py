"""Sabit mini-yığın CPU çıkarım süresi ölçümünü yeniden çalıştırır."""
import argparse, os, time
from pathlib import Path
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from realwaste_deney import transfer, MODELS, download_and_find
p=argparse.ArgumentParser();p.add_argument('--data-dir',default='data');p.add_argument('--results',default='sonuclar');p.add_argument('--out',default='latency_yeni.csv');p.add_argument('--threads',type=int,default=5);a=p.parse_args()
tf.config.threading.set_intra_op_parallelism_threads(a.threads);tf.config.threading.set_inter_op_parallelism_threads(2)
r=Path(a.results);dataset=download_and_find(Path(a.data_dir));df=pd.read_csv(r/'split_manifest.csv');sample=df[df.split=='test'].head(48)
imgs=[]
for path in sample.path:
    with Image.open(dataset/path) as im:imgs.append(np.array(ImageOps.exif_transpose(im).convert('RGB').resize((96,96),Image.Resampling.LANCZOS),np.uint8))
x=tf.convert_to_tensor(np.stack(imgs));rows=[]
for name in MODELS:
    tf.keras.backend.clear_session()
    if name in MODELS[:4]:
        base,prep=transfer(name,96);head=tf.keras.models.load_model(r/f'{name}_head.keras');f=lambda x:head(base(prep(tf.cast(x,tf.float32)),training=False),training=False)
    else:
        model=tf.keras.models.load_model(r/f'{name}.keras');f=lambda x:model(tf.cast(x,tf.float32),training=False)
    for _ in range(3):f(x).numpy()
    t=[]
    for _ in range(8):
        st=time.perf_counter();f(x).numpy();t.append((time.perf_counter()-st)*1000/len(x))
    rows.append(dict(model=name,median_ms_per_image=np.median(t),min_ms_per_image=min(t),max_ms_per_image=max(t),batch=len(x),repetitions=8,threads=a.threads));print(rows[-1])
pd.DataFrame(rows).to_csv(a.out,index=False)
