# RetinaFIVES: Segmentasi Pembuluh Darah Retina dan Klasifikasi Normal vs Retinopati Diabetik

Aplikasi desktop (Python + Tkinter) untuk memisahkan pembuluh darah pada citra fundus dataset **FIVES**, menghitung empat fitur bentuk pembuluh, lalu mengklasifikasikan retina sebagai **Normal** atau **Retinopati Diabetik (DR)**.

Proyek UAS mata kuliah Pengolahan Citra Digital, Teknologi Informasi, Universitas Lambung Mangkurat.
Orlando Sugian (2410817210017).

> Alat bantu belajar dan penelitian akademik, **bukan** alat diagnosis medis.

![Tampilan aplikasi dengan ground truth](ss/05_hasil_dengan_ground_truth.png)

## Cara kerja

| Tahap | Isi |
|---|---|
| **Input** | Citra fundus RGB, diperkecil ke 1024 × 1024 piksel. Citra yang bukan foto retina ditolak lebih dulu (`cek_fundus.py`). |
| **Preprocessing** | Selisih bottom-hat − top-hat (menekan pantulan cahaya), CLAHE, filter Wiener, lalu pemilihan kanal hijau. |
| **Segmentasi** | Laplacian of Gaussian multi-skala, filter bilateral, lalu *double threshold* dengan rekonstruksi morfologi. |
| **Output 1** | Peta biner pembuluh darah. |
| **Fitur** | D (kepadatan pembuluh), W (ketebalan rata-rata), Nb (jumlah titik cabang), T (kelokan). |
| **Output 2** | Klasifikasi Normal / DR dengan SVM (`model_terbaik.joblib`). |

Metode segmentasi mengacu pada Abdushkour dkk. (2023); dataset dari Jin dkk. (2022), *FIVES: A fundus image dataset for artificial intelligence based vessel segmentation*.

## Hasil

Segmentasi pada 760 citra FIVES dibanding ground truth:

| Dice | Sensitivitas | Spesifisitas | Akurasi |
|---:|---:|---:|---:|
| 0,671 | 0,709 | 0,956 | 0,930 |

Klasifikasi Normal vs DR pada 80 citra uji:

| Model | Akurasi | Presisi | Recall | F1 |
|---|---:|---:|---:|---:|
| **SVM** | **0,738** | 0,806 | 0,625 | 0,704 |
| KNN | 0,725 | 0,781 | 0,625 | 0,694 |

## Menjalankan aplikasi (macOS)

Butuh Python 3.10 atau lebih baru.

```bash
cd folder/gui
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Setelah `.venv` terpasang, aplikasi juga bisa dibuka dengan klik dua kali `jalankan_app.command`.

## Cara pakai

1. **Pilih citra fundus** (PNG, JPG, BMP, TIF).
2. *(Opsional)* **Ground truth**: pilih mask pembuluh dengan nama yang sama agar Dice, Se, Sp, dan Acc ikut dihitung.
3. Klik **Proses**. Satu citra butuh sekitar 5–10 detik di CPU.
4. Klik **Simpan hasil** untuk menyimpan gambar gabungan (4 panel, atau 5 panel bila ada ground truth) ke PNG.

Area kanan menampilkan citra asli, hasil preprocessing, hasil segmentasi, overlay, dan ground truth bila dipilih. Warna overlay: hijau = benar, merah = salah deteksi, biru = terlewat.

Tersedia tiga tema (Dark, Light, Burgundy) lewat menu **Tema**; pilihan tersimpan otomatis di `gui_settings.json`.

| Dark | Light | Burgundy |
|---|---|---|
| ![Dark](ss/01_tema_dark.png) | ![Light](ss/02_tema_light.png) | ![Burgundy](ss/03_tema_burgundy.png) |

## Isi repositori

| Berkas / folder | Keterangan |
|---|---|
| `app.py` | Aplikasi GUI (Tkinter + ttkbootstrap). |
| `fives_pipeline.py` | Pipeline preprocessing, segmentasi, fitur, dan metrik. |
| `cek_fundus.py` | Pemeriksaan apakah citra masukan benar foto fundus. |
| `model_terbaik.joblib` | Model SVM terlatih beserta parameter segmentasi. |
| `parameter_terbaik.json` | Parameter cadangan bila model tidak tersedia. |
| `requirements.txt` | Daftar library. |
| `jalankan_app.command` | Peluncur aplikasi untuk macOS. |
| `ss/` | Tangkapan layar aplikasi dan hasil pengujian. |
| `notebooks/` | Notebook Google Colab untuk pengujian dan pelatihan: `01_segmentasi_FIVES` (segmentasi versi awal dan evaluasi), `01b_penyempurnaan_segmentasi_FIVES` (penyetelan dan alur sederhana), `02_fitur_klasifikasi_N_vs_DR` (ekstraksi fitur, SVM vs KNN, dan pembuatan `model_terbaik.joblib`). |
| `eksperimen_4kelas/` | Percobaan tambahan klasifikasi 4 kelas (Normal, AMD, DR, glaukoma); tidak dipakai oleh aplikasi. |

## Catatan

- **Versi scikit-learn.** Model disimpan dengan scikit-learn 1.6.1. Versi lain tetap bisa memuat model, tetapi dapat muncul peringatan versi. Untuk hasil yang sama persis: `pip install scikit-learn==1.6.1`.
- **Error `No module named '_tkinter'`.** Python dari Homebrew perlu `brew install python-tk`; Python dari python.org sudah membawa Tkinter.
- **Tanpa `model_terbaik.joblib`** aplikasi tetap berjalan, tetapi hanya menampilkan segmentasi dan fitur, tanpa klasifikasi.
- Model hanya mengenal kelas Normal dan DR, jadi citra AMD atau glaukoma tetap akan dipaksa ke salah satu dari dua kelas itu.
