# MLOps RE503: Experiment Tracking dengan MLflow

**Nama:** Nur Hafidzatun Nabila
**NIM:** 4222401012
**Mata kuliah:** RE503 Computer Vision dan Deep Learning (Praktik Pertemuan 9)

---

## 1. Tujuan

Di Project 1 (PJ1) aku melatih beberapa model YOLO dengan pengaturan berbeda (E1, E2, E3). Hasilnya tersebar di banyak folder dan susah dibandingkan. Di praktik ini aku:

1. mencatat semua eksperimen ke satu tempat memakai **MLflow**,
2. menambah satu eksperimen baru (**E4**),
3. mengukur kecepatan model (**FPS**), dan
4. memilih satu model terbaik yang disebut **champion**, berdasarkan akurasi **dan** kecepatan.

## 2. Penjelasan singkat

**MLflow** adalah library Python untuk mencatat eksperimen machine learning. Setiap kali model dilatih, parameter, hasil (metrik), grafik, dan file modelnya disimpan rapi. Semuanya bisa dilihat dan dibandingkan lewat dashboard di browser. Satu kali training disebut **run**.

Empat eksperimen yang dibandingkan:

| Run | Model | Perubahan | Keterangan |
| --- | --- | --- | --- |
| E1_pretrained | `yolo26n.pt` | - | Pakai bobot pretrained, `imgsz` 416, 30 epoch |
| E2_scratch | `yolo26n.yaml` | tanpa pretrained | Dilatih dari nol |
| E3_tuning | `yolo26n.pt` | `imgsz=640` | Gambar diproses di ukuran lebih besar |
| E4_epochs50 | `yolo26n.pt` | `epochs=50` | Sama seperti E1, hanya epoch ditambah |

Semua run memakai dataset yang sama (`dataset_v1`, sidik jari label `96476E70E523`), `batch` 16, dan `seed` 0.

Metrik yang dipakai:

- **mAP50-95**: ukuran akurasi model. Makin tinggi makin bagus.
- **FPS**: berapa gambar yang bisa diproses model dalam 1 detik. Makin tinggi makin cepat.

## 3. Isi repo

```
MlOps-RE503-Hafizatun/
├── README.md
├── mlflow.db                      <- catatan semua run MLflow
├── requirements.txt
├── script/
│   └── 08_catat_mlflow.py         <- skrip pencatat ke MLflow (dari dosen)
├── hasil_praktik/
│   ├── hasil_praktik_4222401012.csv / .txt   <- ringkasan hasil PJ1
│   ├── E1_pretrained/             <- args.yaml, results.csv, results.png, confusion_matrix.png
│   ├── E2_scratch/
│   ├── E3_tuning/
│   └── E4_epochs50/
├── model/
│   └── best_E4_champion.pt        <- model champion (untuk pertemuan 10)
└── images/                        <- screenshot hasil praktik
```

## 4. Langkah-langkah

Semua perintah dijalankan di **PowerShell** dari folder project.

**a. Buka folder project dan terminal**

Folder project di laptopku:

```
C:\Users\user\OneDrive\Documents\semester 5\503\Project MlOps MlFlow\Project-1-Computer-Vision-and-Deep-Learning-main
```

Buka folder itu di File Explorer, klik kotak alamat di atas, ketik `powershell`, lalu tekan Enter. Atau, dari PowerShell biasa:

```powershell
cd "C:\Users\user\OneDrive\Documents\semester 5\503\Project MlOps MlFlow\Project-1-Computer-Vision-and-Deep-Learning-main"
```

**b. Pasang MLflow dan Ultralytics** (Python 3.12)

```powershell
pip install mlflow
pip install ultralytics
```

**c. Taruh `08_catat_mlflow.py` di folder project**, sejajar dengan folder `hasil_praktik`.

**d. Catat E1, E2, E3 ke MLflow** (tidak melatih ulang)

```powershell
python 08_catat_mlflow.py --nim 4222401012
```

**e. Latih E4** (satu perubahan dari E1: epoch jadi 50)

```powershell
python -c "from ultralytics import settings; settings.update({'mlflow': False})"
yolo detect train model=yolo26n.pt data=dataset_v1/data.yaml epochs=50 imgsz=416 batch=16 seed=0 pretrained=True project=hasil_praktik name=E4_epochs50
```

Kalau hasilnya tersimpan di `runs\detect\hasil_praktik\E4_epochs50-2`, salin ke `hasil_praktik`:

```powershell
Copy-Item -Recurse "runs\detect\hasil_praktik\E4_epochs50-2" "hasil_praktik\E4_epochs50"
```

**f. Catat ulang semua run dan ukur FPS** (di CPU laptop)

```powershell
python 08_catat_mlflow.py --nim 4222401012 --ukur-fps
```

Selama pengukuran FPS, jangan membuka program berat supaya angkanya adil.

**g. Buka dashboard MLflow** (lihat bagian 5)

**h. Bandingkan run, pilih champion, lalu beri tag** `stage = champion` dan `alasan` di run yang terpilih.

## 5. Cara membuka MLflow di browser

1. Buka PowerShell di folder project (lihat langkah 4a), lalu jalankan:

   ```powershell
   python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```

2. Terminal akan terlihat diam. Itu normal, artinya dashboard menyala. **Jangan ditutup** selama dashboard dipakai.
3. Buka browser, lalu masuk ke:

   ```
   http://127.0.0.1:5000
   ```

4. Klik tombol **Model training** di kiri atas, lalu klik experiment **`pj1-4222401012`**.

Repo ini juga bisa dicoba langsung: clone repo, buka PowerShell di foldernya, lalu jalankan perintah nomor 1. Metrik, parameter, dan tag semua run akan tampil. Catatan: file artefak (misalnya `best.pt` di tab Artifacts) menunjuk ke folder di laptopku, jadi tidak ikut terbuka di komputer lain. Model champion disediakan terpisah di `model/`.

## 6. Hasil

### 6.1 Mencatat eksperimen ke MLflow

Dashboard MLflow berisi experiment `pj1-4222401012` dengan run E1, E2, dan E3. Kolom `val_mAP50_95` dan `imgsz` ditampilkan di tabel.

<img src="images/01-daftar-experiment.jpeg" width="700" alt="Daftar experiment">

<img src="images/03-daftar-run-dengan-metrik.jpeg" width="700" alt="Daftar run E1 sampai E3 dengan metrik">

### 6.2 Membandingkan E1, E2, dan E3

Halaman Compare menyorot parameter yang berbeda antar run, yaitu `imgsz`, `model`, dan `pretrained`.

<img src="images/04-compare-grafik-3-run.jpeg" width="700" alt="Grafik compare 3 run">

<img src="images/06-compare-parameters-3-run.jpeg" width="700" alt="Parameter 3 run">

<img src="images/07-compare-metrics-3-run.jpeg" width="700" alt="Metrik 3 run">

Pada tahap ini E1 sempat ditandai sebagai champion sementara, sebelum E4 dan FPS ada.

<img src="images/11-overview-e1-champion-sementara.jpeg" width="700" alt="E1 champion sementara">

Grafik training E3 (artefak `results.png`):

<img src="images/10-artifacts-e3-results.jpeg" width="700" alt="Artefak E3">

### 6.3 Mengukur FPS (E1 sampai E3)

<img src="images/12-ukur-fps-3-run.jpeg" width="600" alt="FPS 3 run">

### 6.4 Eksperimen E4 (epoch 30 menjadi 50)

E4 memakai pengaturan yang sama persis dengan E1, hanya `epochs` yang diubah. Pengaturan E1 dibaca dari `args.yaml`:

<img src="images/14-pengaturan-e1-args-yaml.jpeg" width="700" alt="args.yaml E1">

Training E4 berjalan dan selesai dalam 0,294 jam (sekitar 18 menit) di CPU:

<img src="images/16-training-e4-berjalan.jpeg" width="700" alt="Training E4 berjalan">

<img src="images/15-training-e4-selesai.jpeg" width="700" alt="Training E4 selesai">

Hasil validasi E4 per kelas:

| Kelas | mAP50-95 |
| --- | --- |
| all | 0,909 |
| car | 0,942 |
| motorcycle | 0,876 |

### 6.5 FPS dan perbandingan empat run

<img src="images/17-ukur-fps-4-run.jpeg" width="600" alt="FPS 4 run">

Daftar run E1 sampai E4 dengan kolom metrik, parameter, dan tag `stage`. Hanya E4 yang bertanda champion:

<img src="images/23-daftar-run-e1-e4.png" width="800" alt="Daftar run E1 sampai E4">

Grafik FPS dan latency keempat run:

<img src="images/24-grafik-fps-latency-4-run.png" width="700" alt="Grafik FPS dan latency">

Grafik akurasi, precision, dan recall keempat run:

<img src="images/25-grafik-akurasi-4-run.png" width="700" alt="Grafik akurasi">

<img src="images/18-compare-parameters-4-run.jpeg" width="500" alt="Parameter 4 run">

<img src="images/20-compare-grafik-4-run.jpeg" width="700" alt="Grafik compare 4 run">

Ringkasan angka (FPS diukur di CPU laptop, perangkat `hafiza15`):

| Run | mAP50-95 val | mAP50 val | Precision | Recall | FPS | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| E1_pretrained | 0,900 | 0,978 | 0,964 | 0,952 | 16,20 | 61,72 |
| E2_scratch | 0,041 | 0,144 | 0,165 | 0,150 | 18,36 | 54,46 |
| E3_tuning | **0,932** | 0,995 | 0,991 | 1,000 | 12,55 | 79,66 |
| **E4_epochs50** | 0,909 | 1,000 | 0,991 | 1,000 | **18,41** | 54,33 |

### 6.6 Memilih champion

**Aturan:** champion adalah run dengan mAP50-95 tertinggi di antara run yang cukup cepat. Aku memakai aturan relatif dari panduan: FPS minimal **80% dari run tercepat**.

- Run tercepat: E4 dengan 18,41 FPS, jadi batas minimalnya sekitar **14,72 FPS**.

| Run | FPS | % dari tercepat | Lolos kecepatan? |
| --- | --- | --- | --- |
| E4_epochs50 | 18,41 | 100% | Ya |
| E2_scratch | 18,36 | 99,7% | Ya, tetapi akurasinya sangat rendah (0,041) |
| E1_pretrained | 16,20 | 88% | Ya |
| E3_tuning | 12,55 | 68% | **Tidak** |

E3 punya akurasi tertinggi (0,932), tetapi tidak lolos kecepatan. Dari run yang lolos, mAP50-95 tertinggi adalah **E4 (0,909)**, di atas E1 (0,900). Jadi tag `stage = champion` dipindah dari E1 ke **E4_epochs50**.

Tag yang dipasang di run E4:

- `stage`: `champion`
- `alasan`: E4 (50 epoch) mAP50-95 0,909 tertinggi di antara run yang lolos kecepatan (FPS 18,41); E3 lebih akurat (0,932) tetapi hanya 12,55 FPS (68% dari tercepat, di bawah batas 80%)

<img src="images/21-tags-champion-e4-a.jpeg" width="700" alt="Tag champion E4 bagian a">

<img src="images/22-tags-champion-e4-b.jpeg" width="700" alt="Tag champion E4 bagian b">

### 6.7 File model champion tersimpan

`best.pt` E4 (5,18 MB) tercatat sebagai artefak di MLflow dan juga disalin ke folder `model/`.

<img src="images/19-artifacts-e4-best-pt.jpeg" width="600" alt="Artefak best.pt E4">

## 7. Kesimpulan

1. MLflow membuat semua eksperimen terkumpul di satu dashboard, lengkap dengan parameter, metrik, grafik, dan file modelnya. Membandingkan run jadi jauh lebih mudah daripada membuka folder satu per satu.
2. **E2** (tanpa pretrained) paling rendah, dengan mAP50-95 hanya 0,041. Data yang sedikit tidak cukup untuk melatih model dari nol.
3. **E3** (`imgsz` 640) paling akurat (0,932), tetapi paling lambat (12,55 FPS), jadi tidak lolos batas kecepatan.
4. **E4** (50 epoch) menjadi champion: mAP50-95 0,909 dengan kecepatan 18,41 FPS.
5. Pilihan champion di PJ1 dulu adalah E3 karena yang dilihat hanya akurasi. Setelah kecepatan ikut dihitung, pilihannya berubah ke E4.

**Catatan jujur:**

- Selisih E4 dan E1 kecil (0,909 dan 0,900), dan data validasi hanya 20 foto, jadi selisih itu belum tentu bermakna.
- FPS di laptop hanya perkiraan. E1 sempat terukur 21,2 FPS pada pengukuran pertama dan 16,2 FPS pada pengukuran kedua, tergantung seberapa sibuk laptopnya. Pengukuran yang sebenarnya dilakukan di perangkat robot (Jetson) pada pertemuan 10.
- Agar orang lain bisa mengulang model ini, dibutuhkan: `best.pt` (folder `model/`), pengaturan training (`args.yaml` di tiap folder run), dan versi dataset (sidik jari label `96476E70E523`).

---

## Lampiran: screenshot tambahan

Daftar run awal (E1 sampai E3, belum ada kolom metrik):

<img src="images/02-daftar-run-e1-e3.jpeg" width="600" alt="Daftar run awal">

Detail run pada halaman Compare (3 run):

<img src="images/05-compare-run-details.jpeg" width="600" alt="Run details">

Metrik inferensi pada halaman Compare (3 run):

<img src="images/08-compare-metrics-inferensi.jpeg" width="600" alt="Metrik inferensi">

Tag pada halaman Compare (3 run):

<img src="images/09-compare-tags-3-run.jpeg" width="600" alt="Tags 3 run">

Tag E1 sebagai champion sementara (sebelum E4):

<img src="images/13-compare-tags-e1-champion.jpeg" width="600" alt="Tag E1 champion sementara">
