"""RealWaste ek deneyler.

A) Çoklu tohum: Özgün CNN ve Özgün CNN-KA her tohumda sıfırdan yeniden eğitilir.
B) Eğitimde hiç görülmeyen bozulmalar: Gauss gürültüsü, yatay hareket bulanıklığı, parlaklık değişimi.
C) Adil baseline: dört hazır ağın sınıflandırma başlığı, CNN-KA ile aynı kural (0,5 olasılıkla bozulmuş eş)
   uygulanarak bozulmuş özelliklerle de eğitilir ("-KA" ekli satırlar).

Ana deneyle (realwaste_deney.py) aynı bölme ve aynı 713 test görüntüsü kullanılır; bölme split_manifest.csv'den okunur.

Çalıştırma:
  python realwaste_ek_deneyler.py --data-dir data --manifest sonuclar/split_manifest.csv --out ek_sonuclar
Duman testi (veri ve internet gerekmez, sonuçlar anlamsızdır):
  python realwaste_ek_deneyler.py --smoke --out ek_smoke --seeds 42 43 --cnn-epochs 7 --head-epochs 3
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import realwaste_deney as rw

K = rw.K
EXTRA = [('gurultu15', 'noise', 15.0), ('gurultu30', 'noise', 30.0),
         ('hareket7', 'motion', 7), ('hareket15', 'motion', 15),
         ('parlak06', 'bright', 0.6), ('parlak15', 'bright', 1.5)]
ORIG_CORRUPT = [c[0] for c in rw.CONDITIONS[1:]]      # eğitimde görülen bozulma aileleri (6 koşul)
HELDOUT = [c[0] for c in EXTRA]                       # eğitimde görülmeyen bozulmalar (6 koşul)
BACKBONES = ['ResNet50', 'DenseNet121', 'MobileNetV2', 'EfficientNetB0']


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', default='data'); p.add_argument('--manifest', default='sonuclar/split_manifest.csv')
    p.add_argument('--out', default='ek_sonuclar'); p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    p.add_argument('--size', type=int, default=96); p.add_argument('--batch', type=int, default=48)
    p.add_argument('--head-epochs', type=int, default=20); p.add_argument('--cnn-epochs', type=int, default=20)
    p.add_argument('--bn-momentum', type=float, default=.90); p.add_argument('--cnn-monitor-start', type=int, default=5)
    p.add_argument('--cnn-patience', type=int, default=5); p.add_argument('--threads', type=int, default=5)
    p.add_argument('--weights', default='imagenet'); p.add_argument('--smoke', action='store_true')
    return p.parse_args()


def make_condition(x, kind, value, rng):
    """Toplu (N,H,W,3, uint8) bozulma. Yeni türler vektörel; eski türler ana koddaki corrupt() ile aynıdır."""
    if kind == 'noise':
        return np.clip(x.astype(np.float32) + rng.normal(0, value, x.shape), 0, 255).round().astype(np.uint8)
    if kind == 'motion':
        L = int(value); left = (L - 1) // 2; right = L - 1 - left
        p = np.pad(x.astype(np.float32), ((0, 0), (0, 0), (left, right), (0, 0)), mode='edge')
        acc = sum(p[:, :, i:i + x.shape[2], :] for i in range(L))
        return (acc / L).round().astype(np.uint8)
    if kind == 'bright':
        return np.clip(x.astype(np.float32) * value, 0, 255).round().astype(np.uint8)
    return np.stack([rw.corrupt(i, kind, value) for i in x])


def smoke_data(size):
    rng = np.random.default_rng(0); xs = []; ys = []
    for c in range(K):
        base = rng.integers(40, 215, 3)
        for _ in range(30):
            xs.append(np.clip(base + rng.normal(0, 25, (size, size, 3)), 0, 255).astype(np.uint8)); ys.append(c)
    x = np.stack(xs); y = np.array(ys); idx = np.arange(len(y))
    tr, rem = train_test_split(idx, test_size=.30, random_state=42, stratify=y)
    va, te = train_test_split(rem, test_size=.50, random_state=42, stratify=y[rem])
    return x, y, tr, va, te


def load_data(a, out):
    if a.smoke: return smoke_data(a.size)
    root = rw.download_and_find(Path(a.data_dir)); df, x = rw.ingest(root, a.size, out); y = df.label.to_numpy()
    mp = Path(a.manifest)
    if mp.exists():
        m = pd.read_csv(mp)
        assert len(m) == len(df) and (m.path.values == df.path.values).all(), 'Manifest ile veri sırası uyuşmuyor'
        tr, va, te = (np.flatnonzero(m.split.values == s) for s in ['train', 'validation', 'test'])
    else:
        print('UYARI: manifest yok, ana deneydeki kuralla (tohum 42) yeniden bölünüyor', flush=True)
        idx = np.arange(len(y)); tr, rem = train_test_split(idx, test_size=.30, random_state=42, stratify=y)
        va, te = train_test_split(rem, test_size=.50, random_state=42, stratify=y[rem])
    return x, y, tr, va, te


def backbone(name, size, weights):
    t = {'ResNet50': (tf.keras.applications.ResNet50, tf.keras.applications.resnet50.preprocess_input),
         'DenseNet121': (tf.keras.applications.DenseNet121, tf.keras.applications.densenet.preprocess_input),
         'MobileNetV2': (tf.keras.applications.MobileNetV2, tf.keras.applications.mobilenet_v2.preprocess_input),
         'EfficientNetB0': (tf.keras.applications.EfficientNetB0, tf.keras.applications.efficientnet.preprocess_input)}
    ctor, prep = t[name]
    base = ctor(include_top=False, pooling='avg', weights=None if weights == 'none' else weights, input_shape=(size, size, 3))
    base.trainable = False
    return base, prep


def summarize(out):
    m = pd.read_csv(out / 'ek_metrics.csv')
    w = m.pivot_table(index=['seed', 'model'], columns='condition', values='macro_f1')
    s = pd.DataFrame({'temiz': w['temiz'], 'gorulen_bozulma_ort': w[ORIG_CORRUPT].mean(axis=1), 'gorulmeyen_bozulma_ort': w[HELDOUT].mean(axis=1)}) * 100
    s.to_csv(out / 'ek_seed_ozet.csv')
    agg = s.groupby('model').agg(['mean', 'std']).round(2); agg.to_csv(out / 'ek_model_ozet.csv')
    cond = m.assign(macro_f1=m.macro_f1 * 100).groupby(['model', 'condition']).macro_f1.agg(['mean', 'std']).round(2)
    cond.to_csv(out / 'ek_kosul_ozet.csv')
    # Eşleştirilmiş fark: KA eksi standart (aynı tohum, aynı mimari)
    rows = []
    for base in ['OzgunCNN'] + BACKBONES:
        ka = base + '-KA'
        if ka not in s.index.get_level_values('model'): continue
        d = s.xs(ka, level='model') - s.xs(base, level='model')
        for col in s.columns:
            rows.append({'model': base, 'olcut': col, 'ort_fark_yp': d[col].mean(), 'std': d[col].std(), 'min': d[col].min(),
                         'maks': d[col].max(), 'pozitif_tohum': int((d[col] > 0).sum()), 'tohum_sayisi': len(d)})
    diff = pd.DataFrame(rows).round(2); diff.to_csv(out / 'ek_fark_ozet.csv', index=False)
    print('\n=== Model özeti (makro F1, %; ortalama ve std; tohumlar arası) ===\n', agg.to_string())
    print('\n=== KA - standart farkı (yüzde puan; aynı tohum) ===\n', diff.to_string(index=False), flush=True)


def main(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tf.config.threading.set_intra_op_parallelism_threads(a.threads); tf.config.threading.set_inter_op_parallelism_threads(2)
    weights = 'none' if a.smoke else a.weights
    x, y, tr, va, te = load_data(a, out)
    xtr, xva, xte = x[tr], x[va], x[te]; ytr, yva, yte = y[tr], y[va], y[te]; del x
    ww = compute_class_weight('balanced', classes=np.arange(K), y=ytr)[ytr]
    rng = np.random.default_rng(2026)
    conds = {'temiz': xte}
    for n, k, v in rw.CONDITIONS[1:] + EXTRA: conds[n] = make_condition(xte, k, v, rng)
    print('SPLIT', len(tr), len(va), len(te), '| koşullar:', list(conds), flush=True)
    path = out / 'ek_metrics.csv'
    done = set(pd.read_csv(path).seed) if path.exists() else set()
    # Hazır ağ özellikleri: temiz eğitim/doğrulama ve tüm test koşulları bir kez hesaplanır
    bb = {}
    for name in BACKBONES:
        base, prep = backbone(name, a.size, weights)
        ext = (lambda base, prep: (lambda b: base(prep(tf.cast(b, tf.float32)), training=False)))(base, prep)
        bb[name] = dict(ext=ext, ftr=rw.predict(ext, xtr, a.batch), fva=rw.predict(ext, xva, a.batch),
                        fte={c: rw.predict(ext, im, a.batch) for c, im in conds.items()})
        print('Özellikler hazır:', name, bb[name]['ftr'].shape, flush=True)
    for seed in a.seeds:
        if seed in done: print('Atlandı (kayıtlı):', seed); continue
        cfg = argparse.Namespace(batch=a.batch, seed=seed, cnn_patience=a.cnn_patience, cnn_monitor_start=a.cnn_monitor_start)
        cp = rw.train_counterpart(xtr, seed + 100); rows = []

        def score(model_name, probs_fn):
            for c in conds:
                p = probs_fn(c).argmax(axis=1); sm, _ = rw.metrics(yte, p)
                rows.append({'seed': seed, 'model': model_name, 'condition': c, 'accuracy': sm['accuracy'], 'macro_f1': sm['macro_f1']})

        for name in ['OzgunCNN', 'OzgunCNN-KA']:
            tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
            model = rw.cnn(a.size, a.bn_momentum); h = rw.fit(model, xtr, ytr, xva, yva, ww, a.cnn_epochs, cfg, cp if name.endswith('-KA') else None)
            print(f'[seed {seed}] {name}: {len(h)} epok', flush=True)
            score(name, lambda c: rw.predict(lambda b: model(tf.cast(b, tf.float32), training=False), conds[c], a.batch))
        for bname, d in bb.items():
            fcp = rw.predict(d['ext'], cp, a.batch)
            for variant in ['', '-KA']:
                tf.keras.utils.set_random_seed(seed)
                head = rw.head(d['ftr'].shape[1])
                h = rw.fit(head, d['ftr'], ytr, d['fva'], yva, ww, a.head_epochs, cfg, fcp if variant else None)
                print(f'[seed {seed}] {bname}{variant}: {len(h)} epok', flush=True)
                score(bname + variant, lambda c: np.asarray(head(d['fte'][c], training=False)))
        pd.DataFrame(rows).to_csv(path, mode='a', header=not path.exists(), index=False)   # her tohumdan sonra kaydet
        print(f'Tohum {seed} kaydedildi', flush=True)
    summarize(out)


if __name__ == '__main__':
    main(get_args())
