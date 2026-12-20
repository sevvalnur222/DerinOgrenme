"""RealWaste: görüntü kalitesi dayanıklılığı ve kontrollü CNN deneyi.
Çalıştırma: python realwaste_deney.py --data-dir work --out results
Python 3.10–3.12; TensorFlow 2.19+, numpy, pandas, scikit-learn, Pillow, matplotlib.
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('OMP_NUM_THREADS','8')
import argparse, hashlib, io, json, platform, shutil, time, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageOps
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CLASSES=['Cardboard','Food Organics','Glass','Metal','Miscellaneous Trash','Paper','Plastic','Textile Trash','Vegetation']
TR=['Karton','Gıda atığı','Cam','Metal','Diğer atık','Kâğıt','Plastik','Tekstil','Bitkisel atık']
K=len(CLASSES)
CONDITIONS=[('temiz','none',0),('coz64','res',64),('coz32','res',32),('jpeg50','jpeg',50),('jpeg20','jpeg',20),('blur1','blur',1.0),('blur2_5','blur',2.5)]
PRETTY={'temiz':'Temiz','coz64':'Çözünürlük 64','coz32':'Çözünürlük 32','jpeg50':'JPEG 50','jpeg20':'JPEG 20','blur1':'Bulanıklık 1,0','blur2_5':'Bulanıklık 2,5'}
MODELS=['ResNet50','DenseNet121','MobileNetV2','EfficientNetB0','OzgunCNN','OzgunCNN-KA']
DISPLAY={'OzgunCNN':'Özgün CNN','OzgunCNN-KA':'Özgün CNN-KA',**{x:x for x in MODELS[:4]}}

def args():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',default='data'); p.add_argument('--out',default='results'); p.add_argument('--seed',type=int,default=42); p.add_argument('--size',type=int,default=96); p.add_argument('--batch',type=int,default=48); p.add_argument('--head-epochs',type=int,default=20); p.add_argument('--cnn-epochs',type=int,default=20); p.add_argument('--threads',type=int,default=5); p.add_argument('--bn-momentum',type=float,default=.90); p.add_argument('--cnn-monitor-start',type=int,default=5); p.add_argument('--cnn-patience',type=int,default=5); p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS); p.add_argument('--resume',action='store_true'); return p.parse_args()

def save_json(path,obj): Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def download_and_find(data):
    data.mkdir(parents=True,exist_ok=True)
    def find():
        for p in [data,*data.rglob('RealWaste')]:
            if all((p/c).is_dir() for c in CLASSES): return p
    root=find()
    if root: return root
    archive=data/'realwaste.zip'
    if not archive.exists():
        for url in ['https://archive.ics.uci.edu/static/public/908/realwaste.zip','https://codeload.github.com/sam-single/realwaste/zip/refs/heads/main']:
            try:
                print('İndiriliyor:',url,flush=True)
                with urllib.request.urlopen(url,timeout=120) as response, open(archive.with_suffix('.tmp'),'wb') as f: shutil.copyfileobj(response,f)
                archive.with_suffix('.tmp').replace(archive)
                if zipfile.is_zipfile(archive): break
                archive.unlink()
            except Exception as e: print('İndirme hatası:',e,flush=True)
        else: raise RuntimeError('RealWaste indirilemedi. UCI 908 veri setini realwaste.zip adıyla veri klasörüne koyun.')
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            dest=(data/m.filename).resolve()
            if not dest.is_relative_to(data.resolve()): raise ValueError('Güvensiz arşiv yolu')
        z.extractall(data)
    root=find()
    if root is None: raise RuntimeError('Sınıf dizinleri bulunamadı')
    return root

def ingest(root,size,out):
    rows=[]; arrays=[]; failures=[]
    for i,cls in enumerate(CLASSES):
        for p in sorted((root/cls).glob('*')):
            if p.suffix.lower() not in ['.jpg','.jpeg','.png']: continue
            try:
                with Image.open(p) as src:
                    im=ImageOps.exif_transpose(src).convert('RGB')
                    h=hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest()
                    w,ht=im.size; x=np.asarray(im.resize((size,size),Image.Resampling.LANCZOS),dtype=np.uint8)
                rows.append({'path':str(p.relative_to(root)),'label':i,'class':cls,'width':w,'height':ht,'pixel_sha256':h}); arrays.append(x)
            except Exception as e: failures.append({'path':str(p.relative_to(root)), 'error':str(e)})
    df=pd.DataFrame(rows); x=np.stack(arrays)
    raw_counts=df.groupby('class').size().reindex(CLASSES,fill_value=0).to_dict()
    conflicts=df.groupby('pixel_sha256')['label'].nunique(); bad=set(conflicts[conflicts>1].index)
    keep=~df.pixel_sha256.isin(bad)&~df.pixel_sha256.duplicated(); removed=df.loc[~keep].copy(); removed.to_csv(out/'removed.csv',index=False)
    df=df.loc[keep].reset_index(drop=True); x=x[keep.to_numpy()]
    audit={'num_raw':len(rows),'num_kept':len(df),'removed':len(removed),'conflicting_hash_groups':len(bad),'unreadable':failures,'raw_class_counts':raw_counts,'kept_class_counts':df.groupby('class').size().reindex(CLASSES,fill_value=0).to_dict(),'size_counts':{f'{w}x{h}':int(n) for (w,h),n in pd.DataFrame(rows).groupby(['width','height']).size().items()}}
    save_json(out/'audit.json',audit); print('AUDIT',json.dumps(audit,ensure_ascii=False),flush=True)
    return df,x

def corrupt(x,kind,value):
    if kind=='none': return x
    im=Image.fromarray(x); n=x.shape[0]
    if kind=='res': im=im.resize((int(value),int(value)),Image.Resampling.BOX).resize((n,n),Image.Resampling.BILINEAR)
    elif kind=='jpeg':
        b=io.BytesIO(); im.save(b,format='JPEG',quality=int(value),subsampling=2); b.seek(0)
        with Image.open(b) as d:return np.array(d.convert('RGB'),dtype=np.uint8)
    elif kind=='blur':im=im.filter(ImageFilter.GaussianBlur(float(value)))
    return np.asarray(im,dtype=np.uint8)

def train_counterpart(x,seed):
    rng=np.random.default_rng(seed); r=[]
    for im in x:
        c=int(rng.integers(0,3))
        if c==0:r.append(corrupt(im,'res',int(rng.integers(36,97))))
        if c==1:r.append(corrupt(im,'jpeg',int(rng.integers(25,76))))
        if c==2:r.append(corrupt(im,'blur',float(rng.uniform(.5,2.3))))
    return np.stack(r)

def make_ds(x,y,batch,seed,weights=None,train=False,counterpart=None):
    if weights is None:ds=tf.data.Dataset.from_tensor_slices((x,y))
    elif counterpart is None:ds=tf.data.Dataset.from_tensor_slices((x,y,weights.astype(np.float32)))
    else:
        ds=tf.data.Dataset.from_tensor_slices((x,counterpart,y,weights.astype(np.float32)))
    if train:ds=ds.shuffle(len(y),seed=seed,reshuffle_each_iteration=True)
    if counterpart is not None:ds=ds.map(lambda a,b,y,w:(tf.cond(tf.random.uniform((),seed=seed)<.5,lambda:b,lambda:a),y,w),num_parallel_calls=1)
    opts=tf.data.Options(); opts.threading.private_threadpool_size=2; opts.threading.max_intra_op_parallelism=1; opts.experimental_deterministic=True
    return ds.batch(batch).with_options(opts).prefetch(1)

def cnn(size,momentum):
    inp=tf.keras.Input((size,size,3),name='RGB'); x=tf.keras.layers.Rescaling(1/255.)(inp)
    for i,f in enumerate([32,64,96,128]):
        x=tf.keras.layers.Conv2D(f,3,padding='same',strides=2 if i==0 else 1,use_bias=False,name=f'conv{i+1}')(x)
        x=tf.keras.layers.BatchNormalization(momentum=momentum,name=f'bn{i+1}')(x); x=tf.keras.layers.Activation('relu',name=f'relu{i+1}')(x)
        x=tf.keras.layers.MaxPooling2D(name=f'pool{i+1}')(x)
    x=tf.keras.layers.GlobalAveragePooling2D()(x); x=tf.keras.layers.Dense(128,activation='relu')(x); x=tf.keras.layers.Dropout(.30)(x)
    return tf.keras.Model(inp,tf.keras.layers.Dense(K,activation='softmax')(x),name='OzgunCNN')

def head(dim):
    inp=tf.keras.Input((dim,)); x=tf.keras.layers.Dense(128,activation='relu')(inp); x=tf.keras.layers.Dropout(.30)(x)
    return tf.keras.Model(inp,tf.keras.layers.Dense(K,activation='softmax')(x))

def transfer(name,size):
    table={'ResNet50':(tf.keras.applications.ResNet50,tf.keras.applications.resnet50.preprocess_input),'DenseNet121':(tf.keras.applications.DenseNet121,tf.keras.applications.densenet.preprocess_input),'MobileNetV2':(tf.keras.applications.MobileNetV2,tf.keras.applications.mobilenet_v2.preprocess_input),'EfficientNetB0':(tf.keras.applications.EfficientNetB0,tf.keras.applications.efficientnet.preprocess_input)}
    ctor,prep=table[name]; base=ctor(include_top=False,pooling='avg',weights='imagenet',input_shape=(size,size,3)); base.trainable=False
    return base,prep

def predict(f,x,batch):return np.concatenate([np.asarray(f(tf.convert_to_tensor(x[i:i+batch]))) for i in range(0,len(x),batch)],axis=0)

def fit(model,x,y,vx,vy,weights,epochs,config,counterpart=None):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    history=model.fit(make_ds(x,y,config.batch,config.seed,weights,True,counterpart),validation_data=make_ds(vx,vy,config.batch,config.seed),epochs=epochs,callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=5 if x.ndim==2 else config.cnn_patience,start_from_epoch=0 if x.ndim==2 else config.cnn_monitor_start,restore_best_weights=True)],verbose=2)
    return pd.DataFrame(history.history).assign(epoch=lambda q:np.arange(1,len(q)+1))

def metrics(y,p):
    pr,re,f1,support=precision_recall_fscore_support(y,p,labels=list(range(K)),zero_division=0)
    return {'accuracy':float(accuracy_score(y,p)),'macro_precision':float(pr.mean()),'macro_recall':float(re.mean()),'macro_f1':float(f1.mean())},pd.DataFrame({'class_index':range(K),'class':CLASSES,'precision':pr,'recall':re,'f1':f1,'support':support})

def append_csv(path,df):
    df.to_csv(path,mode='a',header=not path.exists(),index=False)

def evaluate(name,f,conditions,test_y,indices,config,out):
    records=[]; perclass=[]; predrows=[]
    for condition,imgs in conditions.items():
        t=time.perf_counter(); probs=predict(f,imgs,config.batch); elapsed=time.perf_counter()-t; p=probs.argmax(axis=1); summary,classes=metrics(test_y,p)
        records.append({'model':name,'condition':condition,'n':len(p),**summary,'seconds_total':elapsed,'ms_per_image':elapsed*1000/len(p)})
        classes.insert(0,'condition',condition); classes.insert(0,'model',name); perclass.append(classes)
        predrows.append(pd.DataFrame({'model':name,'condition':condition,'sample_id':indices,'y_true':test_y,'y_pred':p,'confidence':probs.max(axis=1)}))
        pd.DataFrame(confusion_matrix(test_y,p,labels=list(range(K))),index=CLASSES,columns=CLASSES).to_csv(out/f'cm_{name}_{condition}.csv')
        print(name,condition,summary,flush=True)
    append_csv(out/'metrics.csv',pd.DataFrame(records)); append_csv(out/'class_metrics.csv',pd.concat(perclass)); append_csv(out/'predictions.csv',pd.concat(predrows))

def macro_f(y,p):
    cm=np.bincount(K*y+p,minlength=K*K).reshape(K,K); d=cm.sum(0)+cm.sum(1); return np.divide(2*np.diag(cm),d,out=np.zeros(K,dtype=float),where=d>0).mean()

def summarize(out,seed):
    m=pd.read_csv(out/'metrics.csv'); pivot=m.pivot(index='model',columns='condition',values='macro_f1').reindex(MODELS).dropna(how='all'); summary=pd.DataFrame({'clean_macro_f1':pivot['temiz'],'corrupted_macro_f1':pivot.drop(columns='temiz').mean(1)}); summary['delta_f1_pp']=100*(summary.clean_macro_f1-summary.corrupted_macro_f1); summary['worst_macro_f1']=pivot.min(1); summary.to_csv(out/'robustness_summary.csv')
    pred=pd.read_csv(out/'predictions.csv'); boot=[]
    if {'OzgunCNN','OzgunCNN-KA'}<=set(pred.model):
        a=pred[pred.model=='OzgunCNN'].pivot(index='sample_id',columns='condition',values='y_pred'); b=pred[pred.model=='OzgunCNN-KA'].pivot(index='sample_id',columns='condition',values='y_pred').reindex(a.index); y=pred[(pred.model=='OzgunCNN')&(pred.condition=='temiz')].set_index('sample_id').reindex(a.index).y_true.to_numpy(int); av=a.to_numpy(int); bv=b.to_numpy(int); rng=np.random.default_rng(seed+77); groups=[np.flatnonzero(y==i) for i in range(K)]; dif=np.empty((500,len(a.columns)))
        for j in range(len(dif)):
            idx=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]); yy=y[idx]; dif[j]=[100*(macro_f(yy,bv[idx,k])-macro_f(yy,av[idx,k])) for k in range(len(a.columns))]
        point=np.array([100*(macro_f(y,bv[:,k])-macro_f(y,av[:,k])) for k in range(len(a.columns))]);
        for k,c in enumerate(a.columns):boot.append({'condition':c,'delta_f1_pp':point[k],'ci_low':np.percentile(dif[:,k],2.5),'ci_high':np.percentile(dif[:,k],97.5)})
        ix=[i for i,c in enumerate(a.columns) if c!='temiz']; boot.append({'condition':'mean_corrupted','delta_f1_pp':point[ix].mean(),'ci_low':np.percentile(dif[:,ix].mean(1),2.5),'ci_high':np.percentile(dif[:,ix].mean(1),97.5)}); pd.DataFrame(boot).to_csv(out/'paired_bootstrap.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#365579','#6485a4','#7e9e75','#c69553','#8b727f','#3d5550'];
    ax=pivot[[c[0] for c in CONDITIONS]].rename(index=DISPLAY,columns=PRETTY).T.plot(kind='bar',figsize=(12,5),color=colors); ax.set_ylabel('Makro F1'); ax.set_ylim(0,1); ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.20),frameon=False); plt.xticks(rotation=25,ha='right'); plt.tight_layout(); plt.savefig(out/'robustness.png',dpi=160); plt.close()
    model_info=pd.read_csv(out/'models.csv'); h=pd.read_csv(out/'history.csv');
    for name,hh in h.groupby('model'):
        fig,ax=plt.subplots(1,2,figsize=(9,3)); ax[0].plot(hh.epoch,hh.loss,label='Eğitim'); ax[0].plot(hh.epoch,hh.val_loss,label='Doğrulama'); ax[0].set(xlabel='Epok',ylabel='Kayıp'); ax[1].plot(hh.epoch,hh.accuracy,label='Eğitim'); ax[1].plot(hh.epoch,hh.val_accuracy,label='Doğrulama'); ax[1].set(xlabel='Epok',ylabel='Doğruluk',ylim=(0,1)); ax[0].legend(frameon=False); ax[1].legend(frameon=False); fig.tight_layout(); fig.savefig(out/f'learning_{name}.png',dpi=160); plt.close(fig)
    print(summary.to_string(),flush=True)

def main(config):
    out=Path(config.out);out.mkdir(parents=True,exist_ok=True); tf.config.threading.set_intra_op_parallelism_threads(config.threads); tf.config.threading.set_inter_op_parallelism_threads(2); tf.keras.utils.set_random_seed(config.seed)
    if not config.resume and (out/'metrics.csv').exists(): raise RuntimeError('Sonuç klasörü boş değil; --resume veya yeni klasör kullanın.')
    root=download_and_find(Path(config.data_dir)); df,x=ingest(root,config.size,out); y=df.label.to_numpy(); allidx=np.arange(len(y)); tr,rem=train_test_split(allidx,test_size=.30,random_state=config.seed,stratify=y); va,te=train_test_split(rem,test_size=.50,random_state=config.seed,stratify=y[rem]); df['split']=''; df.loc[tr,'split']='train'; df.loc[va,'split']='validation'; df.loc[te,'split']='test'; df.to_csv(out/'split_manifest.csv',index_label='sample_id'); df.groupby(['class','split']).size().unstack(fill_value=0).reindex(CLASSES).to_csv(out/'split_counts.csv')
    xtr,xva,xte=x[tr],x[va],x[te]; ytr,yva,yte=y[tr],y[va],y[te]; del x
    cw=compute_class_weight('balanced',classes=np.arange(K),y=ytr); ww=cw[ytr];
    save_json(out/'config.json',{**vars(config),'tensorflow':tf.__version__,'numpy':np.__version__,'platform':platform.platform(),'gpu':[str(z) for z in tf.config.list_physical_devices('GPU')],'labels':CLASSES,'splits':{'train':len(tr),'validation':len(va),'test':len(te)},'class_weights':{c:float(w) for c,w in zip(CLASSES,cw)},'conditions':CONDITIONS,'data_url':'https://archive.ics.uci.edu/dataset/908/realwaste'})
    conditions={'temiz':xte}
    for n,k,v in CONDITIONS[1:]:conditions[n]=np.stack([corrupt(i,k,v) for i in xte])
    print('SPLIT',len(tr),len(va),len(te),flush=True)
    example=xte[0]; fig,axes=plt.subplots(1,7,figsize=(14,2.6));
    for ax,(n,_,_) in zip(axes,CONDITIONS):ax.imshow(conditions[n][0]);ax.set_title(PRETTY[n],fontsize=9);ax.axis('off')
    fig.tight_layout();fig.savefig(out/'distortions.png',dpi=160);plt.close(fig)
    done=set(pd.read_csv(out/'metrics.csv').model) if config.resume and (out/'metrics.csv').exists() else set()
    counterpart=None
    for name in config.models:
        if name in done:continue
        print('MODEL:',name,flush=True);tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(config.seed); total_start=time.perf_counter()
        if name in MODELS[:4]:
            base,prep=transfer(name,config.size); extract=lambda batch:base(prep(tf.cast(batch,tf.float32)),training=False)
            t=time.perf_counter(); ftr=predict(extract,xtr,config.batch); fva=predict(extract,xva,config.batch); feat_sec=time.perf_counter()-t; model=head(ftr.shape[1]); t=time.perf_counter(); hist=fit(model,ftr,ytr,fva,yva,ww,config.head_epochs,config); train_sec=time.perf_counter()-t
            f=lambda batch:model(extract(batch),training=False); params=base.count_params()+model.count_params(); trainable=sum(int(np.prod(v.shape)) for v in model.trainable_weights); model.save(out/f'{name}_head.keras')
        else:
            model=cnn(config.size,config.bn_momentum); feat_sec=0; t=time.perf_counter()
            if name.endswith('-KA') and counterpart is None:counterpart=train_counterpart(xtr,config.seed+100)
            hist=fit(model,xtr,ytr,xva,yva,ww,config.cnn_epochs,config,counterpart if name.endswith('-KA') else None); train_sec=time.perf_counter()-t; f=lambda batch:model(tf.cast(batch,tf.float32),training=False); params=model.count_params(); trainable=sum(int(np.prod(v.shape)) for v in model.trainable_weights); model.save(out/f'{name}.keras')
        # Warm-up before timed evaluation; input preprocessing included, disk I/O excluded.
        _=f(tf.convert_to_tensor(xte[:config.batch])).numpy(); evaluate(name,f,conditions,yte,te,config,out); hist.insert(0,'model',name); append_csv(out/'history.csv',hist)
        append_csv(out/'models.csv',pd.DataFrame([{'model':name,'params':params,'trainable_params':trainable,'epochs':len(hist),'best_epoch':int(hist.loc[hist.epoch>=(1 if name in MODELS[:4] else config.cnn_monitor_start+1),'val_loss'].idxmin()+1),'feature_extraction_seconds':feat_sec,'training_seconds':train_sec,'total_seconds':time.perf_counter()-total_start}]))
        print('COMPLETED:',name,flush=True)
    summarize(out,config.seed)

if __name__=='__main__':main(args())
