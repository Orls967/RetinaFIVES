"""Eksperimen 4 kelas (N, D, A, G) FIVES, versi lokal. Dijalankan: python eksperimen_4kelas.py
Lingkungan: FIVES_DIR (default ~/Downloads/FIVES), EKS_DIR (keluaran). Tahap tersimpan; aman dijalankan ulang (melanjutkan)."""
import os, sys
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
import matplotlib; matplotlib.use('Agg')
from pathlib import Path
import numpy as np, pandas as pd, cv2, matplotlib.pyplot as plt, warnings, time
from tqdm import tqdm
from joblib import Parallel, delayed
warnings.filterwarnings('ignore')
FIVES_DIR = Path(os.environ.get('FIVES_DIR', '/Users/orl123456/Downloads/FIVES'))
EKS = Path(os.environ.get('EKS_DIR', str(Path(__file__).resolve().parent / 'hasil_eksperimen_4kelas'))); EKS.mkdir(parents=True, exist_ok=True)
SEED = 42
URUT = ['N', 'D', 'A', 'G']
_f = sorted((FIVES_DIR / 'images').glob('*.png'))
df = pd.DataFrame(dict(id=[p.stem for p in _f], kelas=[p.stem[-1] for p in _f], img_path=[str(p) for p in _f]))
if os.environ.get('UJI_KECIL'):                         # hanya untuk uji cepat kode
    df = df.groupby('kelas').head(int(os.environ['UJI_KECIL'])).sort_values('id').reset_index(drop=True)
print(df.kelas.value_counts().to_dict(), '| total', len(df))
y = df.kelas.map({k: i for i, k in enumerate(URUT)}).values
yk = df.kelas.values

CACHE = EKS / 'citra_1024.npy'
def baca1024(p):
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)                  # 2048 px penuh
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return cv2.resize(im, (1024, 1024), interpolation=cv2.INTER_AREA)
if CACHE.exists():
    IMG = np.load(CACHE)
else:
    IMG = np.stack(Parallel(n_jobs=-1, verbose=3)(delayed(baca1024)(p) for p in df.img_path))
    np.save(CACHE, IMG)
print(IMG.shape, IMG.dtype, f'{IMG.nbytes/1e9:.2f} GB', flush=True)

from scipy import ndimage as ndi
from scipy.stats import skew, kurtosis
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage import morphology
S = 2   # skala terhadap versi 512 px (jari-jari struktur dikalikan S)

def fov_mask(rgb):
    m = ndi.binary_fill_holes(ndi.binary_opening(rgb[:, :, 0] > 20, iterations=3 * S))
    lab, n = ndi.label(m)
    if n > 1:
        m = lab == (1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))))
    return ndi.binary_erosion(m, iterations=max(2, rgb.shape[0] // 60))

def fitur_tangan(rgb):
    H = rgb.shape[0]
    fov = fov_mask(rgb)
    f = {}
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV); lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    for nama, ch in [('R', rgb[:, :, 0]), ('G', rgb[:, :, 1]), ('B', rgb[:, :, 2]), ('S', hsv[:, :, 1]), ('V', hsv[:, :, 2]),
                     ('L', lab[:, :, 0]), ('a', lab[:, :, 1]), ('b', lab[:, :, 2])]:
        v = ch[fov].astype(float)
        f.update({f'{nama}_mean': v.mean(), f'{nama}_std': v.std(), f'{nama}_skew': skew(v), f'{nama}_kurt': kurtosis(v),
                  f'{nama}_p05': np.percentile(v, 5), f'{nama}_p95': np.percentile(v, 95)})
    f['rg_ratio'] = f['R_mean'] / (f['G_mean'] + 1e-6)
    f['fov_area'] = fov.mean()
    g = cv2.createCLAHE(2.0, (8, 8)).apply(rgb[:, :, 1])
    se = morphology.disk(15 * S)
    wt = morphology.white_tophat(g, se).astype(float); bt = morphology.black_tophat(g, se).astype(float)
    for nama, t in [('terang', wt), ('gelap', bt)]:
        v = t[fov]; th = v.mean() + 2 * v.std()
        mk = (t > th) & fov
        lab_, n = ndi.label(mk)
        luas = np.bincount(lab_.ravel())[1:] if n else np.array([0])
        f.update({f'bercak_{nama}_frac': mk.sum() / fov.sum(), f'bercak_{nama}_n': int((luas >= 5 * S * S).sum()),
                  f'bercak_{nama}_luasmaks': luas.max() / fov.sum(), f'{nama}_energi': v.mean()})
    r = cv2.GaussianBlur(rgb[:, :, 0], (0, 0), 12 * S).astype(float); r[~fov] = 0
    od = r >= np.percentile(r[fov], 97)
    lab_, n = ndi.label(od)
    if n:
        k = 1 + int(np.argmax(ndi.sum(od, lab_, range(1, n + 1))))
        ys, xs = np.where(lab_ == k)
        f.update(od_luas=len(ys) / fov.sum(), od_y=ys.mean() / H, od_x=xs.mean() / H)
        cy, cx = int(ys.mean()), int(xs.mean()); w = 10 * S
        f['od_kontras'] = g[max(0, cy - w):cy + w, max(0, cx - w):cx + w].astype(float).mean() - g[fov].mean()
    else:
        f.update(od_luas=0, od_y=.5, od_x=.5, od_kontras=0)
    lbp = local_binary_pattern(g, 8, 2, 'uniform')
    h = np.bincount(lbp[fov].astype(int), minlength=10)[:10].astype(float); h /= h.sum()
    f.update({f'lbp{i}': h[i] for i in range(10)})
    c0 = H // 4; g64 = (g // 4).astype(np.uint8)[c0:H - c0, c0:H - c0]
    gl = graycomatrix(g64, [2 * S, 5 * S], [0, np.pi / 2], levels=64, symmetric=True, normed=True)
    for p in ['contrast', 'homogeneity', 'energy', 'correlation']:
        f[f'glcm_{p}'] = float(graycoprops(gl, p).mean())
    bv = morphology.black_tophat(g, morphology.disk(6 * S)).astype(float)
    f['pembuluh_kasar'] = float((bv[fov] > bv[fov].mean() + bv[fov].std()).mean())
    return {k: float(v) for k, v in f.items()}

csv_h = EKS / 'fitur_tangan.csv'
if csv_h.exists():
    FH = pd.read_csv(csv_h)
else:
    rows = Parallel(n_jobs=-1, verbose=5)(delayed(fitur_tangan)(IMG[i]) for i in range(len(df)))
    FH = pd.DataFrame(rows); FH.insert(0, 'id', df.id.values); FH.insert(1, 'kelas', yk)
    FH.to_csv(csv_h, index=False)
Xh = FH.drop(columns=['id', 'kelas']).values
print(Xh.shape)
print(FH.groupby('kelas')[['G_mean', 'rg_ratio', 'bercak_terang_frac', 'bercak_gelap_frac', 'od_luas', 'od_kontras', 'pembuluh_kasar']].mean().round(4).to_string())

import torch, torch.nn as nn, torch.nn.functional as Fn, torchvision
import contextlib
dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
print('device:', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else ('(Apple GPU / MPS)' if dev == 'mps' else '(TANPA GPU: bagian C dilewati)'), flush=True)
def amp():
    return torch.autocast('cuda', dtype=torch.float16) if dev == 'cuda' else contextlib.nullcontext()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
INP = 640

def ke_tensor(idx, aug=False):
    x = torch.from_numpy(IMG[idx]).to(dev).permute(0, 3, 1, 2).float() / 255.
    n = x.shape[0]
    if aug:                       # rotasi, skala, geser, flip, kecerahan/kontras (semua di GPU)
        th = (torch.rand(n, device=dev) * 2 - 1) * np.pi
        sc = 1 / (0.9 + 0.2 * torch.rand(n, device=dev))
        fl = (torch.rand(n, device=dev) < 0.5).float() * 2 - 1
        tx, ty = [(torch.rand(n, device=dev) * 2 - 1) * 0.06 for _ in range(2)]
        A = torch.zeros(n, 2, 3, device=dev)
        A[:, 0, 0] = torch.cos(th) * sc * fl; A[:, 0, 1] = -torch.sin(th) * sc; A[:, 0, 2] = tx
        A[:, 1, 0] = torch.sin(th) * sc * fl; A[:, 1, 1] = torch.cos(th) * sc;  A[:, 1, 2] = ty
        grid = Fn.affine_grid(A, (n, 3, INP, INP), align_corners=False)
        x = Fn.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
        x = (x * (0.85 + 0.3 * torch.rand(n, 1, 1, 1, device=dev)) + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.1).clamp(0, 1)
    else:
        x = Fn.interpolate(x, size=(INP, INP), mode='bilinear', align_corners=False, antialias=True)
    return ((x - MEAN) / STD).contiguous(memory_format=torch.channels_last)

def resnet(pretrained=True, n_out=None):
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    if n_out: m.fc = nn.Linear(2048, n_out)
    else: m.fc = nn.Identity()
    return m.to(dev).to(memory_format=torch.channels_last)

# ---- B. fitur beku (rata-rata citra asli dan cermin)
npz_c = EKS / 'fitur_cnn_beku.npy'
if npz_c.exists():
    Xc = np.load(npz_c)
elif dev != 'cpu':
    net = resnet(True).eval(); out = []
    with torch.no_grad(), amp():
        for i in tqdm(range(0, len(df), 16)):
            x = ke_tensor(np.arange(i, min(i + 16, len(df))))
            out.append(((net(x) + net(torch.flip(x, [3]))) / 2).float().cpu().numpy())
    Xc = np.concatenate(out); np.save(npz_c, Xc); del net
else:
    Xc = None
print('fitur CNN beku:', None if Xc is None else Xc.shape)

# ---- C. fine-tuning ResNet50 seluruh jaringan, 5-lipatan, simpan prediksi tiap lipatan
from sklearn.model_selection import StratifiedKFold
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
folds = list(cv.split(np.zeros(len(y)), y))
EPOCH, BS, LR = 30, 8, 2e-4
oof_ft = np.zeros((len(y), 4), np.float32)
if dev != 'cpu':
    for k, (tr, te) in enumerate(folds):
        f_out = EKS / f'ft_fold{k}.npy'
        if f_out.exists():
            oof_ft[te] = np.load(f_out); print(f'lipatan {k}: dimuat'); continue
        torch.manual_seed(SEED + k); rng = np.random.default_rng(SEED + k)
        net = resnet(True, 4)
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
        steps = EPOCH * (len(tr) // BS)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
        scaler = torch.amp.GradScaler('cuda', enabled=(dev == 'cuda')); crit = nn.CrossEntropyLoss(label_smoothing=0.1)
        t0 = time.time()
        for ep in range(EPOCH):
            net.train(); perm = rng.permutation(tr); tot = 0
            for i in range(0, len(perm) - BS + 1, BS):
                b = perm[i:i + BS]
                x = ke_tensor(b, aug=True); yy = torch.from_numpy(y[b]).to(dev)
                with amp():
                    loss = crit(net(x), yy)
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
                tot += loss.item()
            if ep % 5 == 4 or ep == EPOCH - 1:
                print(f'lipatan {k} epoch {ep+1}/{EPOCH} loss {tot/(len(perm)//BS):.3f} | {(time.time()-t0)/60:.1f} mnt')
        net.eval(); P = []
        with torch.no_grad(), amp():
            for i in range(0, len(te), 16):
                x = ke_tensor(te[i:i + 16])
                P.append(((net(x).softmax(1) + net(torch.flip(x, [3])).softmax(1)) / 2).float().cpu().numpy())
        oof_ft[te] = np.concatenate(P); np.save(f_out, oof_ft[te])
        print(f'lipatan {k} selesai: akurasi {np.mean(oof_ft[te].argmax(1) == y[te]):.3f}')
        del net, opt; (torch.cuda.empty_cache() if dev == 'cuda' else (torch.mps.empty_cache() if dev == 'mps' else None))
    np.save(EKS / 'oof_finetune.npy', oof_ft)

from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, ConfusionMatrixDisplay, recall_score, classification_report

inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
def model(nama):
    if nama == 'SVM RBF':
        return GridSearchCV(make_pipeline(StandardScaler(), SVC(class_weight='balanced')),
                            {'svc__C': [1, 10, 100], 'svc__gamma': ['scale', 0.001, 0.01]}, cv=inner, scoring='balanced_accuracy', n_jobs=-1)
    if nama == 'Regresi logistik':
        return GridSearchCV(make_pipeline(StandardScaler(), PCA(0.98, random_state=SEED), LogisticRegression(max_iter=5000, class_weight='balanced')),
                            {'logisticregression__C': [0.01, 0.1, 1]}, cv=inner, scoring='balanced_accuracy', n_jobs=-1)
    return GridSearchCV(RandomForestClassifier(500, class_weight='balanced', random_state=SEED, n_jobs=1),
                        {'max_features': ['sqrt', 0.2], 'min_samples_leaf': [1, 3]}, cv=inner, scoring='balanced_accuracy', n_jobs=-1)

sets = {'A. Fitur tangan': Xh}
if Xc is not None:
    sets['B. CNN beku'] = Xc; sets['A+B gabungan'] = np.hstack([Xh, Xc])
hasil, preds = [], {}
def catat(sn, mn, p):
    rec = recall_score(y, p, labels=range(4), average=None)
    hasil.append(dict(fitur=sn, model=mn, akurasi=accuracy_score(y, p), akurasi_seimbang=balanced_accuracy_score(y, p),
                      **{f'recall_{k}': r for k, r in zip(URUT, rec)}))
    preds[(sn, mn)] = p
    print(f'{sn:16s} | {mn:17s} | akurasi {hasil[-1]["akurasi"]:.3f} | recall', dict(zip(URUT, rec.round(2))))
for sn, X in sets.items():
    for mn in ['SVM RBF', 'Regresi logistik', 'Random forest']:
        catat(sn, mn, cross_val_predict(model(mn), X, y, cv=cv))
if dev != 'cpu' and oof_ft.any():
    catat('C. Fine-tuning', 'ResNet50 (seluruh jaringan)', oof_ft.argmax(1))
R = pd.DataFrame(hasil).round(3); R.to_csv(EKS / 'hasil_4kelas_eksperimen.csv', index=False)
print(R.sort_values('akurasi', ascending=False).to_string())

best = R.sort_values('akurasi', ascending=False).iloc[0]
p = preds[(best.fitur, best.model)]
print('Terbaik:', best.fitur, '+', best.model, '| akurasi', best.akurasi, '| akurasi seimbang', best.akurasi_seimbang)
print(classification_report(y, p, target_names=URUT, digits=3))
fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay(confusion_matrix(y, p), display_labels=URUT).plot(ax=ax, colorbar=False)
ax.set_title(f'4 kelas: {best.fitur}'); plt.tight_layout()
plt.savefig(EKS / 'cm_4kelas_terbaik.png', dpi=150); plt.close()
m = np.isin(y, [0, 1])
print(f'Pembanding: dari prediksi 4 kelas yang sama, N vs DR saja akurasi {np.mean(p[m] == y[m]):.3f} (SVM fitur pembuluh 2 kelas pada UAS: 0.738, data uji 80 citra)')