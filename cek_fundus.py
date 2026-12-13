"""Pemeriksaan awal: apakah citra masukan tampak seperti citra fundus retina (bentuk FOV bulat, sudut gelap, dominasi warna merah).
Aturan sederhana (heuristik), bukan pengklasifikasi: hanya menolak citra yang jelas bukan fundus."""
import numpy as np
import cv2
from scipy import ndimage as ndi


def cek_fundus(rgb, verbose=False):
    """rgb: array uint8 HxWx3 (RGB). Mengembalikan (ok, alasan, metrik)."""
    h0, w0 = rgb.shape[:2]
    s = 256.0 / max(h0, w0)
    img = cv2.resize(rgb, (max(1, int(w0 * s)), max(1, int(h0 * s))), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    R, G, B = (img[:, :, i].astype(float) for i in range(3))

    # 1) FOV: area terang (kanal merah > 20, sama dengan pipeline), komponen terbesar
    m = ndi.binary_fill_holes(ndi.binary_opening(R > 20, iterations=2))
    lab, n = ndi.label(m)
    if n == 0:
        return False, 'tidak ada area retina yang terdeteksi', {}
    sizes = ndi.sum(m, lab, range(1, n + 1))
    fov = lab == (1 + int(np.argmax(sizes)))
    area = fov.mean()
    ys, xs = np.where(fov)
    bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    aspect = bw / bh
    fill = fov.sum() / float(bh * bw)                 # lingkaran sempurna = pi/4 = 0.785
    # 2) sudut gelap (di luar FOV)
    k = max(2, int(0.12 * min(h, w)))
    corners = np.concatenate([R[:k, :k].ravel(), R[:k, -k:].ravel(), R[-k:, :k].ravel(), R[-k:, -k:].ravel()])
    corner_mean = corners.mean()
    # 3) warna di dalam FOV
    r, g, b = R[fov].mean(), G[fov].mean(), B[fov].mean()
    rg = r / (g + 1e-6)
    met = dict(area=round(float(area), 3), aspect=round(float(aspect), 3), fill=round(float(fill), 3),
               corner=round(float(corner_mean), 1), rg=round(float(rg), 3), r=round(float(r), 1), g=round(float(g), 1), b=round(float(b), 1))
    if not (0.35 <= area <= 0.92):
        return False, 'bentuk dan luas area retina tidak sesuai', met
    if not (0.75 <= aspect <= 1.33):
        return False, 'area retina tidak berbentuk bulat', met
    if not (0.68 <= fill <= 0.90):
        return False, 'area retina tidak berbentuk lingkaran', met
    if corner_mean > 45:
        return False, 'sudut citra tidak gelap seperti citra fundus', met
    if not (rg > 1.12 and g > b):
        return False, 'warna tidak khas citra fundus (tidak didominasi merah)', met
    return True, 'terdeteksi sebagai citra fundus', met
