APLIKASI GUI - Segmentasi Pembuluh Retina dan Klasifikasi Normal vs DR
=====================================================================

ISI FOLDER INI
  app.py               aplikasi (Tkinter + ttkbootstrap)
  fives_pipeline.py    kode pipeline segmentasi + fitur (versi notebook 01b)
  requirements.txt     daftar library (termasuk ttkbootstrap==2.2.7)
  gui_settings.json    menyimpan pilihan tema terakhir (otomatis dibuat)
  model_terbaik.joblib <-- TARUH DI SINI (hasil notebook 02, ada di Drive: UAS_PCD/hasil_v2/)

LANGKAH (Mac, lewat Terminal; di Antigravity: buka folder ini, lalu Terminal > New Terminal)
  1. Pastikan Python 3.10+ :           python3 --version
  2. Masuk ke folder ini :             cd /lokasi/folder/gui
  3. Buat lingkungan virtual :         python3 -m venv .venv
                                       source .venv/bin/activate
  4. Pasang library :                  pip install -r requirements.txt
     (samakan versi scikit-learn dengan Colab: lihat catatan di bawah)
  5. Taruh model_terbaik.joblib di folder ini.
  6. Jalankan :                        python app.py

CARA PAKAI
  Pilih citra fundus -> (opsional) pilih ground truth -> Proses.
  Panel kontrol berada di kolom kiri:
  - KONTROL: pilih citra, pilih ground truth (aktif setelah citra dipilih), proses, simpan hasil.
  - FITUR PEMBULUH: tabel fitur D, W, Nb, T.
  - HASIL KLASIFIKASI (Output 2): label berbentuk chip (Normal / DR) dan keyakinan/skor SVM.
  - METRIK GROUND TRUTH: Dice, Se, Sp, Acc bila ground truth dipilih dan sudah diproses.
  - TEMA: dropdown Combobox di kiri bawah untuk mengganti tema antara:
      * Dark (bawaan)
      * Light
      * Burgundy
    Pilihan tema otomatis tersimpan di gui_settings.json.
  Area kanan menampilkan grid 3x2 berisi citra asli, preprocessing, hasil segmentasi (Output 1),
  overlay, ground truth (muncul saat dipilih), serta kartu legenda warna overlay & waktu proses.
  "Simpan hasil" menyimpan gambar gabungan (4 panel tanpa ground truth, 5 panel dengan ground truth) ke PNG.

CATATAN PENTING
  - Versi scikit-learn: model disimpan dengan versi scikit-learn milik Colab. Di Colab jalankan
        import sklearn; print(sklearn.__version__)
    lalu di Mac:  pip install scikit-learn==<versi itu>
    (bila tidak sama, model bisa gagal dimuat atau memberi peringatan).
  - Error "No module named '_tkinter'" : Python dari Homebrew perlu   brew install python-tk
    (Python dari python.org sudah membawa Tkinter).
  - Satu citra butuh sekitar 5-10 detik di CPU (resolusi kerja 1024 px).
  - Tanpa model_terbaik.joblib aplikasi tetap jalan, tetapi hanya menampilkan segmentasi dan fitur.
