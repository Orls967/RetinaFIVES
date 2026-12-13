"""
Segmentasi pembuluh darah retina pada citra FIVES mengikuti Abdushkour dkk. (2023, PLOS ONE),
ditambah ekstraksi fitur pembuluh untuk klasifikasi Normal vs DR.

Tahapan (versi penuh):
  1. resize 584x584 + FOV mask
  2. bottom-hat - top-hat          (Persamaan 2.1-2.2 laporan; Eq. 3 jurnal)
  3. homomorphic filtering          (Persamaan 2.4; Eq. 8 jurnal)
  4. Wiener adaptif 3x3             (Persamaan 2.5; Eq. 9-11 jurnal)
  5. kanal hijau
  6. LoG orde-2 anisotropik multi-skala: sigma_v {4,5}, faktor panjang {0.5..3.5}, 12 orientasi,
     normalisasi sigma_u^alpha * sigma_v^beta (alpha=1, beta=0.5)   (Eq. 12-13 jurnal)
  7. anisotropic diffusion Perona-Malik, berhenti saat laju perubahan entropi stabil
  8. double threshold: marker = mu + k*sigma (jurnal: mu - 0.7 sigma pada citra pembuluh-gelap),
     mask = rata-rata histogram piksel tepi; rekonstruksi morfologi; hapus objek < 70 px

Versi sederhana (pembanding, Subbab 3.5.10): homomorphic -> CLAHE, anisotropic diffusion -> bilateral.

Penyempurnaan v2 (semua opsional; dengan size=584, gt_interp='nearest', shape_max_width=None hasilnya sama dengan v1):
  - Resolusi kerja bisa > 584 (mis. 1024). Parameter berukuran piksel ditulis dalam satuan citra 584 dan
    diskalakan otomatis: faktor s = sisi_citra / 584 (sigma, top-hat, rim, Wiener, bilateral; min_size x s^2).
  - Ground truth diperkecil dengan INTER_AREA lalu ambang 0.5 (tidak putus-putus seperti nearest neighbour).
  - Filter bentuk: komponen dengan ketebalan rata-rata (luas / panjang skeleton) > shape_max_width dibuang
    (gumpalan lesi / pantulan, bukan pembuluh yang memanjang).
  - p['simple'] memilih versi sederhana; p['no_enh'] melewati tahap perbaikan citra (untuk pengujian pembanding).
"""
import time
import warnings
import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.signal import wiener
from skimage import morphology, measure
from skimage.metrics import structural_similarity

warnings.filterwarnings('ignore')
np.seterr(all='ignore')

N = 584
DEFAULT = dict(
    tophat_radius=8,            # jari-jari elemen struktur (px)
    homo_d0=30, homo_gl=0.5, homo_gh=2.0,
    wiener_win=3,
    sigma_v=(4, 5), length_factors=(0.5, 1, 1.5, 2, 2.5, 3, 3.5), n_orient=12, alpha=1.0, beta=0.5,
    diff_kappa=30, diff_lambda=0.25, diff_max_iter=20, diff_tol=1e-3,
    k_marker=0.7,               # marker = mu + k*sigma (jurnal: 0.7)
    edge_percentile=90,         # piksel tepi = gradien di atas persentil ini (untuk T_L)
    min_size=70,
    rim=8,
    log_norm='paper',           # 'paper' | 'l1'
    enh_mode='bh_minus_th',     # 'bh_minus_th' (jurnal) | 'inv_plus'
    mask_mode='edge',           # 'edge' (jurnal) | 'sigma'
    k_mask=0.6,
    shape_max_width=None,       # v2: filter bentuk (px, satuan 584); None = mati
    simple=False,               # v2: True = versi sederhana (CLAHE + bilateral)
    no_enh=False,               # v2: True = tanpa perbaikan citra (pembanding)
)
REF = 584                       # resolusi acuan parameter (tinggi citra DRIVE pada jurnal)


def scaled(p, side):
    """Skala parameter berukuran piksel dari satuan 584 ke resolusi kerja."""
    s = side / REF
    q = dict(p)
    q['_s'] = s
    q['tophat_radius'] = max(1, int(round(p['tophat_radius'] * s)))
    q['sigma_v'] = tuple(v * s for v in p['sigma_v'])
    q['rim'] = int(round(p['rim'] * s))
    q['min_size'] = int(round(p['min_size'] * s * s))
    w = int(round(p['wiener_win'] * s)); q['wiener_win'] = w + (w % 2 == 0)
    if p['shape_max_width'] is not None:
        q['shape_max_width'] = p['shape_max_width'] * s
    return q


# ---------------------------------------------------------------- 1. baca, resize, FOV
def load_pair(img_path, gt_path=None, size=N, gt_interp='area'):
    rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    gt = None
    if gt_path is not None:
        g = (cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32)
        if gt_interp == 'nearest':                       # cara v1
            gt = cv2.resize(g, (size, size), interpolation=cv2.INTER_NEAREST) > 0.5
        else:                                            # v2: porsi piksel pembuluh >= 50%
            gt = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA) >= 0.5
    return rgb, gt


def fov_mask(rgb, erode=None):
    if erode is None:
        erode = max(1, int(round(4 * rgb.shape[0] / REF)))
    r = rgb[:, :, 0].astype(float)
    m = r > 20
    m = ndi.binary_fill_holes(morphology.binary_opening(m, morphology.disk(3)))
    lab = measure.label(m)
    if lab.max() > 1:
        m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return morphology.binary_erosion(m, morphology.disk(erode))


def norm01(x, fov, lo=1, hi=99):
    v = x[fov]
    a, b = np.percentile(v, lo), np.percentile(v, hi)
    return np.clip((x - a) / (b - a + 1e-9), 0, 1) * fov


# ---------------------------------------------------------------- 2-5. perbaikan citra
def tophat_diff(g, radius):
    se = morphology.disk(radius)
    return morphology.black_tophat(g, se) - morphology.white_tophat(g, se)


def homomorphic(img, d0=30, gl=0.5, gh=2.0):
    lg = np.log1p(img)
    F = np.fft.fftshift(np.fft.fft2(lg))
    h, w = img.shape
    u, v = np.meshgrid(np.arange(w) - w / 2, np.arange(h) - h / 2)
    H = (gh - gl) * (1 - np.exp(-(u ** 2 + v ** 2) / d0 ** 2)) + gl
    return np.expm1(np.real(np.fft.ifft2(np.fft.ifftshift(H * F))))


def enhance(rgb, fov, p, simple=False):
    """Mengembalikan citra hasil perbaikan (pembuluh = terang), dan kanal hijau asli."""
    g = rgb[:, :, 1].astype(float) / 255.0
    g_fill = np.where(fov, g, g[fov].mean())          # isi luar FOV agar tidak muncul tepi palsu
    se = morphology.disk(p['tophat_radius'])
    if p['enh_mode'] == 'bh_minus_th':                  # Eq. 3 jurnal: T_b - T_t (pembuluh -> terang)
        t = morphology.black_tophat(g_fill, se) - morphology.white_tophat(g_fill, se)
    elif p['enh_mode'] == 'inv_plus':                   # varian: (1 - g) + T_b - T_t
        t = (1 - g_fill) + morphology.black_tophat(g_fill, se) - morphology.white_tophat(g_fill, se)
    else:                                               # 'inv_g_bh': (1 - g) + T_b  -> pembuluh terang, tanpa top-hat
        t = (1 - g_fill) + morphology.black_tophat(g_fill, se)
    t = norm01(t, fov)
    if p.get('no_enh'):                                 # pembanding: LoG langsung pada kanal hijau dibalik
        return norm01(1 - g_fill, fov), g * fov
    if simple:
        t8 = (t * 255).astype(np.uint8)
        e = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(t8) / 255.0
    else:
        e = homomorphic(t, p['homo_d0'], p['homo_gl'], p['homo_gh'])
    e = np.nan_to_num(wiener(e, (p['wiener_win'], p['wiener_win'])))
    return norm01(e, fov), g * fov


# ---------------------------------------------------------------- 6. LoG anisotropik multi-skala
_KCACHE = {}


def _kernels_fft(shape, p):
    key = (shape, tuple(p['sigma_v']), tuple(p['length_factors']), p['n_orient'], p['alpha'], p['beta'], p['log_norm'])
    if key in _KCACHE:
        return _KCACHE[key]
    _KCACHE.clear()                                    # simpan satu set kernel saja (hemat RAM di 1024 px)
    H, W = shape
    out = []
    for sv in p['sigma_v']:
        for f in p['length_factors']:
            su = f * sv
            r = int(np.ceil(3 * max(su, sv)))
            y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
            for th in np.arange(p['n_orient']) * np.pi / p['n_orient']:
                u = x * np.cos(th) - y * np.sin(th)       # arah panjang pembuluh
                v = x * np.sin(th) + y * np.cos(th)       # arah melintang
                g = np.exp(-(u ** 2) / (2 * su ** 2) - (v ** 2) / (2 * sv ** 2)) / (2 * np.pi * su * sv)
                k = (v ** 2 - sv ** 2) / sv ** 4 * g       # turunan kedua melintang
                k -= k.mean()
                if p['log_norm'] == 'paper':
                    k *= (su ** p['alpha']) * (sv ** p['beta'])   # normalisasi skala sigma_u^a * sigma_v^b
                else:
                    k /= np.abs(k).sum()                          # varian: energi kernel disamakan
                kp = np.zeros((H, W))
                kp[:k.shape[0], :k.shape[1]] = k
                kp = np.roll(kp, (-r, -r), axis=(0, 1))       # pusat kernel di (0,0)
                out.append(np.fft.rfft2(kp).astype(np.complex64))
    _KCACHE[key] = out
    return out


def log_response(e, fov, p):
    pad = max(64, int(np.ceil(3 * max(p['length_factors']) * max(p['sigma_v']))) + 8)   # >= jari-jari kernel
    e = np.where(fov, e, e[fov].mean())          # luar FOV diisi rata-rata agar tepi lingkaran tidak terdeteksi
    img = np.pad(e, pad, mode='reflect')
    Fi = np.fft.rfft2(img)
    R = np.full(img.shape, -np.inf)
    for Kf in _kernels_fft(img.shape, p):
        R = np.maximum(R, -np.fft.irfft2(Fi * Kf, s=img.shape))   # punggungan terang -> respons positif
    R = R[pad:-pad, pad:-pad]
    return norm01(np.clip(R, 0, None), fov)


# ---------------------------------------------------------------- 7. anisotropic diffusion
def _entropy(x, m):
    h, _ = np.histogram(x[m], bins=256, range=(0, 1))
    q = h[h > 0] / h.sum()
    return -(q * np.log2(q)).sum()


def aniso_diffusion(img, fov, kappa=30, lam=0.25, max_iter=20, tol=1e-3):
    u = img * 255.0
    e_prev = _entropy(img, fov)
    it = 0
    for it in range(1, max_iter + 1):
        dn = np.roll(u, -1, 0) - u; ds = np.roll(u, 1, 0) - u
        de = np.roll(u, -1, 1) - u; dw = np.roll(u, 1, 1) - u
        c = lambda d: np.exp(-(d / kappa) ** 2)
        u = u + lam * (c(dn) * dn + c(ds) * ds + c(de) * de + c(dw) * dw)
        e_now = _entropy(np.clip(u / 255, 0, 1), fov)
        if abs(e_now - e_prev) < tol:
            break
        e_prev = e_now
    return np.clip(u / 255, 0, 1) * fov, it


# ---------------------------------------------------------------- 8. double threshold + rekonstruksi
def double_threshold(R, fov, k_marker=0.7, edge_percentile=90, min_size=70, mask_mode='edge', k_mask=0.6):
    v = R[fov]
    mu, sd = v.mean(), v.std()
    t_u = mu + k_marker * sd                                      # ambang ketat -> marker
    gm = np.hypot(ndi.sobel(R, 0), ndi.sobel(R, 1))
    edges = fov & (gm > np.percentile(gm[fov], edge_percentile))
    t_l = R[edges].mean() if mask_mode == 'edge' else mu + k_mask * sd   # mask
    if t_l > t_u:
        t_l = t_u
    marker = (R > t_u) & fov
    mask = (R > t_l) & fov
    rec = morphology.reconstruction(marker.astype(np.uint8), mask.astype(np.uint8), method='dilation') > 0
    B = morphology.remove_small_objects(rec, min_size)
    return B, (t_l, t_u)


def component_width(B):
    """Label komponen dan ketebalan rata-rata tiap komponen = luas / panjang skeleton (px)."""
    lab, n = ndi.label(B, structure=np.ones((3, 3)))
    if n == 0:
        return lab, np.zeros(1)
    area = np.bincount(lab.ravel(), minlength=n + 1).astype(float)
    skl = np.bincount(lab[morphology.skeletonize(B)], minlength=n + 1).astype(float)
    width = area / np.maximum(skl, 1)
    width[0] = 0
    return lab, width


def shape_filter(B, max_width):
    """Buang komponen yang menggumpal (ketebalan rata-rata > max_width), pertahankan yang memanjang."""
    if max_width is None or not B.any():
        return B
    lab, width = component_width(B)
    return (width <= max_width)[lab] & B


# ---------------------------------------------------------------- alur lengkap
def segment(rgb, p=None, simple=False):
    p = scaled({**DEFAULT, **(p or {})}, rgb.shape[0])
    simple = simple or bool(p['simple'])
    s = p['_s']
    t0 = time.time()
    fov = fov_mask(rgb)
    fov_in = morphology.binary_erosion(fov, morphology.disk(p['rim']))   # buang pita tepi FOV
    enh, green = enhance(rgb, fov, p, simple)
    R = log_response(enh, fov, p)
    if simple:
        d = max(3, int(round(7 * s))) | 1
        Rd = norm01(cv2.bilateralFilter((R * 255).astype(np.uint8), d, 40, 7 * s) / 255.0, fov)
        iters = 0
    else:
        Rd, iters = aniso_diffusion(R, fov, p['diff_kappa'], p['diff_lambda'], p['diff_max_iter'], p['diff_tol'])
    Rd = Rd * fov_in
    B, th = double_threshold(Rd, fov_in, p['k_marker'], p['edge_percentile'], p['min_size'], p['mask_mode'], p['k_mask'])
    B = shape_filter(B, p['shape_max_width'])
    return dict(fov=fov, fov_in=fov_in, green=green, enh=enh, log=R, diff=Rd, bin=B, iters=iters, thresholds=th,
                seconds=time.time() - t0)


# ---------------------------------------------------------------- evaluasi
def metrics(B, GT, fov):
    b, g = B[fov], GT[fov]
    tp = np.sum(b & g); tn = np.sum(~b & ~g); fp = np.sum(b & ~g); fn = np.sum(~b & g)
    acc = (tp + tn) / b.size
    mse = np.mean((b.astype(float) - g.astype(float)) ** 2)
    return dict(Se=tp / (tp + fn + 1e-9), Sp=tn / (tn + fp + 1e-9), Acc=acc, Presisi=tp / (tp + fp + 1e-9),
                Dice=2 * tp / (2 * tp + fp + fn + 1e-9), IoU=tp / (tp + fp + fn + 1e-9), MSE=mse,
                PSNR=10 * np.log10(1 / max(mse, 1e-12)),
                SSIM=structural_similarity((B & fov).astype(float), (GT & fov).astype(float), data_range=1))


# ---------------------------------------------------------------- fitur pembuluh
def features(B, fov):
    """D (kepadatan), W (ketebalan rata-rata, px), Nb (titik cabang), T (kelokan)."""
    sk = morphology.skeletonize(B)
    D = B.sum() / fov.sum()
    dt = ndi.distance_transform_edt(B)
    W = float((2 * dt[sk]).mean()) if sk.any() else 0.0
    k8 = np.ones((3, 3), int)
    nb = ndi.convolve(sk.astype(int), k8, mode='constant') - sk
    branch = sk & (nb >= 3)
    Nb = int(measure.label(branch, connectivity=2).max())   # klaster cabang dihitung sekali
    seg = sk & ~morphology.binary_dilation(branch, morphology.disk(1))
    lab = measure.label(seg, connectivity=2)
    k4 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]); kd = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]])
    nseg = ndi.convolve(seg.astype(int), k8, mode='constant') - seg
    T = []
    for rp in measure.regionprops(lab):
        if rp.area < 10:
            continue
        c = rp.coords
        ends = [q for q in c if nseg[q[0], q[1]] == 1]
        if len(ends) < 2:
            continue
        chord = np.hypot(*(np.array(ends[0]) - np.array(ends[-1])))
        if chord <= 0:
            continue
        sub = lab == rp.label
        n4 = ndi.convolve(sub.astype(int), k4, mode='constant')
        ndg = ndi.convolve(sub.astype(int), kd, mode='constant')
        a4 = n4[sub].sum() / 2
        ad = (ndg[sub] * (n4[sub] < 2)).sum() / 2
        T.append(max((a4 + np.sqrt(2) * ad) / chord, 1.0))
    return dict(D=float(D), W=W, Nb=Nb, T=float(np.mean(T)) if T else 1.0), sk
