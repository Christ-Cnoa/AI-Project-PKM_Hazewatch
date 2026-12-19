# Dokumentasi Teknis HazeWatch AI

**Pemetaan dan Prediksi Dini Kerentanan Kebakaran Lahan Gambut Kalimantan Menggunakan Random Forest, NASA FIRMS, dan Open-Meteo API**

Dokumen ini menjelaskan aplikasi HazeWatch AI dari atas ke bawah: arsitektur, alur program, logika training model AI (beserta alasan di balik setiap keputusan), lalu penjelasan kode baris per baris untuk setiap file.

---

## Daftar Isi

1. [Gambaran Umum](#1-gambaran-umum)
2. [Struktur Folder](#2-struktur-folder)
3. [Cara Menjalankan](#3-cara-menjalankan)
4. [Alur Program](#4-alur-program)
5. [Logika Training Model AI dan Alasannya](#5-logika-training-model-ai-dan-alasannya)
6. [Penjelasan Kode Baris per Baris: Machine Learning (`ml/`)](#6-penjelasan-kode-baris-per-baris-machine-learning-ml)
7. [Penjelasan Kode Baris per Baris: Backend (`backend/`)](#7-penjelasan-kode-baris-per-baris-backend-backend)
8. [Penjelasan Kode: Frontend (`frontend/`)](#8-penjelasan-kode-frontend-frontend)
9. [Referensi API](#9-referensi-api)
10. [Keterbatasan dan Catatan untuk Naskah PKM](#10-keterbatasan-dan-catatan-untuk-naskah-pkm)
11. [Pertanyaan yang Mungkin Diajukan Juri](#11-pertanyaan-yang-mungkin-diajukan-juri)

> **Catatan nomor baris.** Nomor baris di dokumen ini mengacu pada versi kode yang ada di file zip yang sama dengan dokumen ini. Kalau kode diubah, nomor barisnya bisa bergeser.

---

## 1. Gambaran Umum

HazeWatch AI adalah aplikasi web yang memperkirakan **tingkat kerentanan kebakaran lahan gambut** di Kalimantan untuk hari ini dan 6 hari ke depan. Hasilnya dibagi menjadi empat kelas:

| Kelas | Nama | Arti |
|---|---|---|
| 0 | Rendah | Gambut masih basah, kebakaran kecil kemungkinannya |
| 1 | Sedang | Gambut mulai mengering |
| 2 | Tinggi | Gambut kering dan mudah terbakar |
| 3 | Siaga Darurat | Potensi kebakaran besar dan kabut asap |

Aplikasi ini **tidak memakai sensor fisik (IoT)** di lapangan. Semua data diambil dari dua sumber data terbuka (*open data*):

- **Open-Meteo API**: data cuaca harian (suhu, kelembapan, curah hujan, angin), baik data masa lalu maupun prakiraan 7 hari.
- **NASA FIRMS API**: titik panas (*hotspot*) kebakaran aktif yang dideteksi satelit (sensor VIIRS/MODIS), hampir *real-time*.

Data tersebut diolah menjadi 7 **fitur**, lalu dimasukkan ke model **Random Forest Classifier** yang sudah dilatih. Model mengeluarkan probabilitas untuk keempat kelas risiko. Hasilnya ditampilkan di dashboard peta interaktif (Leaflet.js).

### Arsitektur

```
┌─────────────────────┐        ┌──────────────────────────────────────────────┐
│   BROWSER (Frontend) │        │              SERVER (Backend, FastAPI)        │
│                     │  HTTP  │                                              │
│  index.html         │ ─────► │  main.py  ── endpoint /api/...               │
│  style.css          │ ◄───── │     │                                        │
│  app.js (Leaflet)   │  JSON  │     ├── sources.py ──► Open-Meteo API (cuaca)│
│                     │        │     │                ──► NASA FIRMS API (titik panas)
└─────────────────────┘        │     ├── geo.py      (peta, grid, jarak)       │
                               │     ├── features.py (daftar fitur & kelas)    │
                               │     └── predictor.py ──► models/hazewatch_rf.pkl
                               └──────────────────────────────────────────────┘
                                                     ▲
                                                     │ dibuat oleh
                               ┌──────────────────────────────────────────────┐
                               │        TRAINING (ml/, dijalankan terpisah)    │
                               │  synthetic_data.py  ─┐                        │
                               │  build_real_dataset ─┼─► data/*.csv           │
                               │                      └─► train_model.py ─► .pkl + metrics.json
                               └──────────────────────────────────────────────┘
```

Ada dua "dunia" yang terpisah:

1. **Dunia training (offline)**: folder `ml/`. Dijalankan sekali (atau sesekali) untuk membuat dataset dan melatih model. Hasilnya file `models/hazewatch_rf.pkl`.
2. **Dunia aplikasi (online)**: folder `backend/` dan `frontend/`. Berjalan terus selama aplikasi dibuka. Backend hanya **memuat** model yang sudah jadi, lalu memakainya untuk memprediksi data cuaca terbaru. Backend tidak melatih ulang model setiap kali dipakai.

Pemisahan ini umum dipakai dalam sistem machine learning. Training butuh waktu dan data banyak, sedangkan prediksi harus cepat (hitungan milidetik).

---

## 2. Struktur Folder

```
hazewatch-ai/
├── backend/                  ← server REST API
│   ├── __init__.py           ← penanda bahwa folder ini adalah package Python (kosong)
│   ├── main.py               ← aplikasi FastAPI: semua endpoint /api/... + menyajikan frontend
│   ├── predictor.py          ← memuat model .pkl dan menjalankan prediksi
│   ├── sources.py            ← mengambil data dari Open-Meteo & NASA FIRMS (+ mode demo)
│   ├── geo.py                ← garis batas Kalimantan, grid analisis, rumus jarak
│   └── features.py           ← daftar fitur model & definisi 4 kelas risiko
├── ml/                       ← training model AI
│   ├── __init__.py
│   ├── synthetic_data.py     ← membuat data latih sintetis (simulasi)
│   ├── build_real_dataset.py ← membuat data latih ASLI dari arsip Open-Meteo + FIRMS
│   └── train_model.py        ← melatih & mengevaluasi Random Forest
├── models/
│   ├── hazewatch_rf.pkl      ← model yang sudah dilatih (format joblib)
│   └── metrics.json          ← hasil evaluasi: akurasi, F1, confusion matrix, dll.
├── data/
│   └── training_data_synthetic.csv   ← dataset latih (sintetis)
├── frontend/
│   ├── index.html            ← kerangka halaman dashboard
│   ├── style.css             ← tampilan (tema gelap)
│   ├── app.js                ← logika dashboard: peta, grafik, panggilan API
│   └── vendor/leaflet/       ← pustaka peta Leaflet.js (disimpan lokal)
├── docs/
│   └── DOKUMENTASI.md        ← dokumen ini
├── requirements.txt          ← daftar pustaka Python yang dibutuhkan
├── .env.example              ← contoh file konfigurasi (kunci API NASA FIRMS)
├── run.bat / run.sh          ← skrip sekali klik untuk menjalankan aplikasi
└── README.md                 ← panduan singkat
```

---

## 3. Cara Menjalankan

1. Pasang **Python 3.10 atau lebih baru**.
2. Windows: klik dua kali `run.bat`. macOS/Linux: jalankan `./run.sh` di terminal.
   Skrip ini membuat *virtual environment* `.venv`, memasang pustaka dari `requirements.txt`, menyalin `.env.example` menjadi `.env`, lalu menyalakan server.
3. Buka **http://127.0.0.1:8000** di browser.
4. (Opsional) Supaya titik panas memakai data satelit asli, minta **MAP_KEY** gratis di https://firms.modaps.eosdis.nasa.gov/api/map_key/ lalu tulis di `.env`:
   ```
   FIRMS_MAP_KEY=kunci_anda
   ```

Perintah training (dijalankan dari folder `hazewatch-ai`):

```bash
python -m ml.synthetic_data                 # buat ulang data sintetis
python -m ml.build_real_dataset             # buat data ASLI 2019–2023 (perlu internet + MAP_KEY)
python -m ml.train_model                    # latih model (pakai data asli kalau ada)
python -m ml.train_model --split time       # latih dengan split berdasarkan waktu (disarankan untuk data asli)
```

---

## 4. Alur Program

### 4.1 Saat server dinyalakan

```
uvicorn backend.main:app
        │
        ▼
main.py baris 12–21   Baca file .env → masukkan ke environment variable
        │                (FIRMS_MAP_KEY, GRID_STEP, HAZEWATCH_DEMO, ...)
        ▼
main.py baris 28–31   Import modul. sources.py membaca environment variable tadi.
        ▼
main.py baris 35–41   Buat aplikasi FastAPI + izinkan CORS
        ▼
main.py baris 43      predictor = Predictor()
        │                └─ predictor.py load():
        │                     ├─ coba muat models/hazewatch_rf.pkl
        │                     ├─ gagal? (file hilang / versi scikit-learn beda / daftar fitur berubah)
        │                     │     └─ latih ulang otomatis lewat ml/train_model.py (~10 detik)
        │                     └─ muat models/metrics.json
        ▼
main.py baris 44      GRID = analysis_grid(0.6)
        │                └─ geo.py: buat titik-titik setiap 0,6° (±67 km) yang jatuh di daratan
        │                   Kalimantan → sekitar 117 titik
        ▼
main.py baris 145     Pasang folder frontend/ di alamat "/" → server siap
```

### 4.2 Saat pengguna membuka dashboard

```
Browser buka http://127.0.0.1:8000
   │
   ├─► server mengirim frontend/index.html, style.css, app.js, leaflet
   │
   ▼
app.js init() (baris 479)
   ├─ GET /api/status          → nama fitur, akurasi model, garis batas Kalimantan
   │                              → gambar garis pantai, atur zoom peta
   ├─ buildSim()               → buat slider simulasi + jalankan prediksi simulasi pertama
   ├─ renderModel()            → GET /api/model → isi tab "Model AI"
   ├─ showDay(0)               → GET /api/risk-grid?day=0 → gambar peta panas risiko hari ini
   ├─ loadHotspots()           → GET /api/hotspots?days=2 → gambar titik api di peta
   └─ preloadAll()             → ambil peta risiko H+1 s.d. H+6 di latar belakang
```

### 4.3 Alur satu prediksi peta risiko (`GET /api/risk-grid?day=0`)

Ini adalah inti aplikasi, jadi diuraikan langkah demi langkah:

```
main.py risk_grid()
 │
 ├─1─ sources.fetch_weather(GRID)               ← 117 titik sekaligus
 │     ├─ sudah ada di cache (< 1 jam)? → pakai cache
 │     ├─ belum → panggil Open-Meteo:
 │     │     latitude=..., longitude=..., daily=suhu,kelembapan,hujan,angin,
 │     │     past_days=31, forecast_days=7
 │     │   → dapat 38 hari data per titik (31 hari lalu + 7 hari ke depan)
 │     ├─ _derive_daily_features(): untuk tiap hari mulai hari ini,
 │     │     hitung precip_7d (jumlah hujan 7 hari) dan dry_days (hari kering beruntun)
 │     └─ gagal (tidak ada internet)? → _demo_weather() (data simulasi)
 │
 ├─2─ sources.fetch_hotspots(2)                  ← titik panas 48 jam terakhir
 │     ├─ ada FIRMS_MAP_KEY? → panggil NASA FIRMS (CSV) → ubah jadi list
 │     └─ tidak ada / gagal → _demo_hotspots()
 │
 ├─3─ Untuk tiap titik grid:
 │     fitur = cuaca hari ke-`day` + hotspots_25km (jumlah titik panas dalam radius 25 km)
 │
 ├─4─ predictor.predict_rows(semua baris)
 │     ├─ ubah jadi matriks angka X (117 baris × 7 kolom)
 │     ├─ model.predict_proba(X) → probabilitas 4 kelas per titik
 │     └─ level = kelas dengan probabilitas tertinggi; hitung risk_index 0–100
 │
 └─5─ Kembalikan JSON: daftar sel (lat, lon, level, warna, fitur) + ringkasan jumlah per kelas
```

### 4.4 Alur klik lokasi di peta (`GET /api/predict?lat=..&lon=..`)

```
Pengguna klik peta
   │
app.js selectLocation()  → pasang penanda, tampilkan "Memindai…"
   │
   ▼  GET /api/predict?lat=-2.21&lon=113.92
main.py predict()
   ├─ fetch_weather([(lat, lon)])     → 7 baris fitur (hari ini … H+6)
   ├─ fetch_hotspots(2)               → semua titik panas Kalimantan
   ├─ hotspots_near(lat, lon)         → hitung yang ≤ 25 km
   ├─ semua 7 hari diberi hotspots_25km yang sama (asumsi persistensi)
   ├─ predict_rows(7 baris)           → 7 prediksi
   └─ JSON: today + forecast[7] + nearby_hotspots
   │
   ▼
app.js renderLocation()  → gauge, bar probabilitas, grafik 7 hari, kartu kondisi, rekomendasi
```

### 4.5 Alur simulasi (`POST /api/predict/manual`)

Pengguna menggeser slider → app.js menunggu 120 ms (agar tidak mengirim permintaan di setiap piksel geseran) → kirim 7 nilai fitur sebagai JSON → `main.py` memvalidasi rentang nilai (`ManualInput`) → `predictor.predict_one()` → hasil langsung tampil di gauge.

Fitur ini berguna untuk presentasi: juri bisa melihat sendiri bahwa model bereaksi masuk akal (misalnya hujan 7 hari dinaikkan → risiko turun).

---

## 5. Logika Training Model AI dan Alasannya

Bagian ini menjawab tiga pertanyaan: **apa** yang dipelajari model, **bagaimana** cara melatihnya, dan **kenapa** dilatih dengan cara itu.

### 5.1 Merumuskan masalah: klasifikasi terawasi (*supervised classification*)

Model belajar dari contoh berpasangan:

```
input  (7 angka kondisi suatu lokasi pada suatu hari)  →  output (kelas risiko 0/1/2/3)
contoh: [34.5°C, 42%, 0 mm, 24 km/j, 1 mm, 28 hari, 18 titik]  →  3 (Siaga Darurat)
```

Setelah melihat ribuan contoh seperti itu, model bisa menebak kelas untuk kondisi baru yang belum pernah dilihat.

**Kenapa klasifikasi 4 kelas, bukan regresi (angka kontinu)?**
- Naskah PKM menetapkan 4 kategori (Rendah, Sedang, Tinggi, Siaga Darurat).
- Kategori lebih mudah ditindaklanjuti. Petugas BPBD atau Manggala Agni bekerja dengan tingkat siaga, bukan dengan angka seperti "0,734".
- Model tetap memberi **probabilitas** tiap kelas. Dari probabilitas ini kita turunkan angka 0–100 (`risk_index`) untuk pewarnaan peta (lihat 5.9). Jadi kita mendapat keduanya.

### 5.2 Fitur yang dipakai dan alasannya

Model memakai 7 fitur. Empat berasal langsung dari Open-Meteo, dua dihitung dari data hujan Open-Meteo, dan satu dari NASA FIRMS.

| Fitur | Sumber | Kenapa berpengaruh terhadap kebakaran gambut |
|---|---|---|
| `temp_max`: suhu maksimum harian (°C) | Open-Meteo | Suhu tinggi mempercepat penguapan sehingga permukaan gambut dan serasah cepat kering. |
| `rh_min`: kelembapan relatif minimum (%) | Open-Meteo | Kelembapan terendah terjadi siang hari, saat api paling mudah menyala. Udara kering "menarik" air dari bahan bakar. Nilai minimum dipakai, bukan rata-rata, karena kondisi terburuk dalam sehari yang menentukan. |
| `precip`: curah hujan hari itu (mm) | Open-Meteo | Hujan hari itu membasahi permukaan dan langsung menurunkan peluang api. |
| `wind_max`: kecepatan angin maksimum (km/jam) | Open-Meteo | Angin menyebarkan api dan bara, serta mempercepat pengeringan. |
| `precip_7d`: total hujan 7 hari terakhir (mm) | Turunan Open-Meteo | Gambut menyimpan air seperti spons. Yang menentukan basah-keringnya gambut adalah **akumulasi** hujan beberapa hari, bukan hujan satu hari saja. Hujan 2 mm hari ini tidak banyak berarti kalau seminggu sebelumnya kering total. |
| `dry_days`: jumlah hari kering berturut-turut (hujan < 1 mm) | Turunan Open-Meteo | Mengukur lamanya kemarau. Semakin panjang, semakin turun muka air tanah gambut, sehingga lapisan gambut yang kering (bisa terbakar) makin tebal. |
| `hotspots_25km`: jumlah titik panas dalam radius 25 km, 48 jam terakhir | NASA FIRMS | Kebakaran gambut sering berawal dari pembakaran untuk membuka lahan dan bisa merambat di bawah permukaan. Kalau di sekitar lokasi sudah ada api, peluang api baru atau api yang meluas jauh lebih besar. |

**Kenapa ada `precip_7d` dan `dry_days`, padahal naskah hanya menyebut 4 variabel cuaca?**
Keempat variabel cuaca itu hanya menggambarkan **satu hari**. Padahal kebakaran gambut ditentukan oleh **riwayat** kekeringan. Konsep ini sama dengan indeks kekeringan pada sistem peringkat bahaya kebakaran yang sudah mapan, seperti *Drought Code* dalam Fire Weather Index (FWI) Kanada, yang menjadi dasar Sistem Peringkat Bahaya Kebakaran (FDRS) di Indonesia. Kedua fitur ini tidak menambah sumber data baru: keduanya dihitung dari data hujan Open-Meteo yang sama. Sebaiknya bagian Metode naskah ditambah satu kalimat yang menyebut kedua fitur turunan ini.

**Kenapa radius 25 km dan jangka 48 jam?**
- **25 km**: grid peta berjarak 0,6° (±67 km). Lingkaran 25 km menutupi sebagian besar satu sel, tanpa ikut menghitung api yang terlalu jauh untuk relevan.
- **48 jam**: satelit VIIRS/MODIS melintas beberapa kali sehari, tetapi awan dan asap bisa menutupi api. Jendela 2 hari membuat hitungan lebih stabil daripada satu kali lintasan saja.

### 5.3 Kenapa Random Forest?

#### Cara kerja Random Forest secara singkat

**1. Satu pohon keputusan (*decision tree*)** adalah rangkaian pertanyaan ya/tidak terhadap fitur, contohnya:

```
                 precip_7d ≤ 12 mm ?
                /                    \
             ya                      tidak
   hotspots_25km ≤ 4 ?             rh_min ≤ 55 % ?
     /          \                   /          \
 dry_days ≤ 9?  SIAGA           SEDANG        RENDAH
   /     \
TINGGI  SIAGA
```

Saat training, pohon memilih pertanyaan (fitur dan ambang batasnya) yang paling baik memisahkan kelas. Ukurannya disebut *Gini impurity*: semakin "murni" isi kelompok hasil pemisahan, semakin baik. Proses ini diulang sampai kelompoknya cukup murni atau mencapai batas kedalaman.

**2. Masalah satu pohon:** satu pohon cenderung **menghafal** data latih (*overfitting*). Perubahan kecil pada data bisa menghasilkan pohon yang sangat berbeda.

**3. Solusi "hutan":** buat **banyak pohon** (di sini 200) yang masing-masing sedikit berbeda:
- **Bagging (bootstrap sampling):** setiap pohon dilatih dengan sampel acak dari data latih (diambil dengan pengembalian), sehingga tiap pohon melihat data yang sedikit berbeda.
- **Acak fitur:** di setiap percabangan, pohon hanya boleh memilih dari sebagian fitur yang diambil acak (bawaan scikit-learn: √7 ≈ 2–3 fitur). Ini mencegah semua pohon memakai fitur yang sama sehingga pohon-pohonnya beragam.
- **Voting:** untuk data baru, setiap pohon memberi probabilitas kelas, lalu probabilitasnya **dirata-rata**. Kesalahan tiap pohon cenderung saling meniadakan, sehingga hasil hutan jauh lebih stabil daripada satu pohon.

#### Alasan memilih Random Forest untuk kasus ini

| Kebutuhan | Kenapa Random Forest cocok |
|---|---|
| Data tabel (baris × kolom angka) | Model berbasis pohon termasuk yang terbaik untuk data tabel berukuran sedang. |
| Hubungan non-linear dan interaksi antar fitur (misalnya panas *tetapi* hujan seminggu = tetap aman) | Pohon menangani "jika A dan B maka …" secara alami, tanpa perlu kita rumuskan sendiri. |
| Tahan terhadap *overfitting* | Rata-rata ratusan pohon yang beragam (lihat poin 3 di atas). |
| Tidak perlu normalisasi data | Pohon hanya membandingkan "lebih besar/kecil dari ambang", sehingga skala angka tidak berpengaruh (lihat 5.5). |
| Bisa dijelaskan (transparansi, sesuai tujuan naskah) | Ada *feature importance* untuk menunjukkan fitur mana yang paling berpengaruh. |
| Memberi probabilitas | `predict_proba` dipakai untuk tingkat keyakinan dan indeks risiko. |
| Ringan | Training ±2 detik dan prediksi 117 titik dalam milidetik, cukup dengan CPU biasa tanpa GPU. |

**Dibandingkan alternatif lain:**

| Algoritma | Kekurangan untuk kasus ini |
|---|---|
| Regresi logistik | Hanya bisa memisahkan kelas secara linear, sehingga tidak menangkap interaksi seperti contoh di atas. |
| SVM | Wajib normalisasi, lambat untuk data besar, dan probabilitasnya tidak alami. |
| Neural network | Butuh data jauh lebih banyak, sulit dijelaskan (*black box*), dan banyak parameter yang perlu diatur. |
| Satu decision tree | Mudah *overfitting* dan tidak stabil. |
| XGBoost / LightGBM | Sering sedikit lebih akurat, tetapi lebih banyak parameter yang harus disetel. Cocok sebagai pembanding di penelitian lanjutan. |

### 5.4 Data latih: dari mana label "risiko" berasal?

Ini bagian terpenting untuk dipahami. Model hanya sebaik data latihnya, dan aplikasi menyediakan **dua jenis** data latih.

#### A. Data sintetis (`ml/synthetic_data.py`), yang dipakai model bawaan saat ini

**Kenapa ada data sintetis?** Data asli membutuhkan akses internet ke arsip Open-Meteo dan NASA FIRMS, MAP_KEY, serta waktu unduh yang lama. Supaya aplikasi bisa langsung dicoba, dikembangkan, dan didemokan, dibuat 20.000 contoh simulasi yang meniru iklim Kalimantan.

**Cara membuatnya:**

1. **Tingkat kekeringan tersembunyi** `d` (0 = puncak musim hujan, 1 = kemarau El Niño) diambil acak dari distribusi Beta(1,6; 1,9). Rata-ratanya ≈ 0,46, sehingga lebih banyak hari basah daripada hari sangat kering, seperti kenyataannya.
2. **Cuaca dibuat berkorelasi dengan `d`** sehingga konsisten satu sama lain:
   - suhu maks ≈ 29 + 7·d °C (+ derau acak) → 29 °C saat basah, ±36 °C saat sangat kering
   - kelembapan min ≈ 86 − 46·d % → 86% saat basah, ±40% saat sangat kering
   - hujan 7 hari mengikuti distribusi Gamma dengan rata-rata ≈ 120·(1−d)² mm
   - peluang hujan hari ini 85% − 75%·d, dengan jumlah hujan mengikuti distribusi eksponensial
   - hari kering beruntun lebih panjang saat d tinggi, dan otomatis 0 kalau hari ini hujan
   - nilai ekstrem dibatasi (hujan ≤ 150 mm/hari, hari kering ≤ 60) agar tetap realistis
3. **Skor bahaya kebakaran** dihitung dengan bobot:

   ```
   skor = 0,27·suhu + 0,25·(kering udara) + 0,20·(kurang hujan 7 hari) + 0,18·(lama kemarau) + 0,10·angin
          − 0,12 jika hujan hari ini > 5 mm  − 0,08 lagi jika > 20 mm
   ```
   Setiap komponen dinormalkan ke rentang 0–1. Bobot terbesar diberikan ke suhu, kelembapan, dan kekeringan jangka panjang, karena faktor-faktor itulah yang menentukan basah-keringnya bahan bakar. Angin hanya mempercepat penyebaran.
4. **Titik panas** diambil dari distribusi Poisson dengan rata-rata `0,03 + 45·skor⁴`. Pangkat 4 membuat api sangat jarang muncul saat basah dan melonjak tajam saat sangat kering, sesuai pola kebakaran nyata di Kalimantan yang meledak di tahun El Niño. Adanya api lalu **menambah** skor (maksimal +0,18).
5. **Derau acak** N(0; 0,035) ditambahkan untuk mewakili faktor yang tidak terukur (jenis lahan, kedalaman gambut, aktivitas manusia). Karena derau inilah model tidak mungkin 100% benar.
6. **Skor dipotong menjadi kelas** dengan ambang 0,38 / 0,53 / 0,70, menghasilkan sebaran kelas ±53% Rendah, 16% Sedang, 14% Tinggi, dan 16% Siaga.

> ⚠️ **Kejujuran ilmiah.** Pada data sintetis, label dibuat dari rumus buatan kita. Jadi akurasi ±90% artinya: "Random Forest berhasil mempelajari kembali rumus tersebut dari contoh-contohnya." Angka itu **bukan** bukti model bisa memprediksi kebakaran sungguhan. Untuk hasil penelitian di naskah PKM, **wajib** memakai data asli (bagian B).

#### B. Data asli (`ml/build_real_dataset.py`), yang disarankan untuk naskah

Untuk setiap titik grid dan setiap hari dalam periode (bawaan 2019–2023):

```
FITUR  = cuaca pada hari t (arsip Open-Meteo) + jumlah titik panas ≤25 km pada hari t-1 dan t
LABEL  = jumlah titik panas ≤25 km pada 3 HARI BERIKUTNYA (t+1, t+2, t+3):
           0 titik      → 0 Rendah
           1–2 titik    → 1 Sedang
           3–9 titik    → 2 Tinggi
           ≥ 10 titik   → 3 Siaga Darurat
```

**Kenapa label diambil dari masa depan (3 hari ke depan)?**
Tujuan aplikasi adalah **peringatan dini**, yaitu memperingatkan **sebelum** api muncul. Kalau labelnya titik panas hari ini, model hanya belajar "mendeteksi" api yang sudah terlihat satelit, dan itu tidak ada gunanya karena FIRMS sudah menampilkannya. Dengan label 3 hari ke depan, model belajar pola: "kondisi seperti ini biasanya diikuti kebakaran dalam beberapa hari."

**Kenapa 3 hari?** Ini kompromi. Jendela yang lebih pendek (1 hari) memberi waktu persiapan yang terlalu singkat dan labelnya sangat acak. Jendela yang lebih panjang (7 hari) membuat hubungan dengan cuaca hari ini makin lemah. Nilainya bisa diubah dengan `--horizon`.

**Kenapa jumlah titik panas dipakai sebagai label?** Tidak ada data harian resmi "lokasi ini terbakar atau tidak" untuk seluruh Kalimantan. Titik panas FIRMS adalah proksi (pengganti) yang paling umum dipakai dalam penelitian kebakaran. Keterbatasannya: api di bawah awan atau asap tebal bisa tidak terdeteksi, ada titik panas palsu (misalnya cerobong industri), dan satu kebakaran besar bisa menghasilkan banyak titik.

**Kenapa periode 2019–2023?** Periode ini mencakup tahun kebakaran besar (2019 dan 2023, tahun El Niño) dan tahun basah (2020–2022, La Niña). Dengan begitu model melihat kedua sisi. Kalau hanya dilatih dengan tahun basah, model tidak akan pernah belajar seperti apa kondisi Siaga Darurat.

### 5.5 Pra-pemrosesan (*preprocessing*)

Langkah-langkah di `train_model.py`:
1. **Hapus baris yang datanya kosong** (`dropna`). Model tidak bisa menerima nilai kosong. Pada data asli, hujan yang kosong dianggap 0 mm, sedangkan suhu, kelembapan, atau angin yang kosong membuat barisnya dibuang.
2. **Pastikan label hanya 0, 1, 2, atau 3.**
3. **Tidak dilakukan normalisasi.** Ini disengaja. Random Forest membuat aturan seperti "suhu ≤ 33,2?". Kalau suhu dinormalisasi, aturannya hanya berganti angka ("suhu_normal ≤ 0,61?") dan hasil pemisahannya persis sama. Jadi normalisasi tidak mengubah apa pun dan hanya menambah langkah yang harus diulang saat prediksi. Naskah PKM bagian Metode no. 2 saat ini menyebut "dilakukan normalisasi skala variabel". Sebaiknya kalimat itu diubah menjadi: *"normalisasi tidak diperlukan karena Random Forest berbasis ambang batas dan tidak sensitif terhadap skala variabel."*

### 5.6 Pembagian data latih dan data uji (80:20)

Data dibagi dua: **80% untuk melatih**, **20% untuk menguji**. Model tidak pernah melihat data uji saat belajar, sehingga skornya mencerminkan kemampuan pada data baru, bukan kemampuan menghafal.

**Mode `random` (bawaan, dipakai untuk data sintetis):**
- Data diacak lalu dibagi.
- `stratify=y` menjaga proporsi kelas tetap sama di kedua bagian. Tanpa ini, bisa saja data uji hanya berisi sedikit kelas Siaga sehingga hasil evaluasinya tidak bisa dipercaya.
- `random_state=42` membuat pengacakan selalu sama di setiap percobaan, sehingga hasilnya bisa diulang (*reproducible*).

**Mode `time` (disarankan untuk data asli): `python -m ml.train_model --split time`**
- 80% hari **terlama** dipakai untuk latih, 20% hari **terbaru** untuk uji.
- **Kenapa?** Pada data asli, kondisi hari ini dan besok di titik yang sama hampir identik. Kalau diacak, hari Senin bisa masuk data latih dan hari Selasa (yang hampir sama) masuk data uji. Model akan terlihat sangat pintar karena sebenarnya "mengintip" jawaban. Ini disebut **kebocoran data (*data leakage*)**, dan skornya menjadi terlalu optimis.
- Split berdasarkan waktu meniru pemakaian nyata: model dilatih dengan masa lalu dan diuji pada masa yang belum pernah dilihatnya. Untuk data 2019–2023, 20% terakhir kira-kira sama dengan tahun 2023, sehingga ujiannya adalah "bisakah model yang belajar dari 2019–2022 memprediksi musim kebakaran 2023?". Ini argumen yang kuat untuk naskah.

### 5.7 Hyperparameter dan alasannya

```python
RandomForestClassifier(
    n_estimators=200,
    max_depth=14,
    min_samples_leaf=4,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
)
```

| Parameter | Nilai | Artinya | Kenapa nilai ini |
|---|---|---|---|
| `n_estimators` | 200 | Jumlah pohon | Semakin banyak pohon, semakin stabil rata-ratanya, tetapi peningkatannya melandai setelah ±100–300 pohon. 200 seimbang antara stabilitas dan kecepatan. |
| `max_depth` | 14 | Kedalaman maksimum pohon (jumlah pertanyaan berurutan) | Membatasi kerumitan agar pohon tidak menghafal derau. Ini sudah diuji: versi awal (300 pohon, tanpa batas kedalaman, `min_samples_leaf=2`) mendapat akurasi 0,900 dengan file model **73 MB**. Versi sekarang mendapat 0,899 dengan file **6 MB**. Hasilnya praktis sama, tetapi model 12× lebih kecil dan lebih cepat dimuat. |
| `min_samples_leaf` | 4 | Minimal 4 contoh di setiap ujung cabang | Mencegah aturan yang hanya berlaku untuk 1–2 contoh (kemungkinan derau), dan membuat probabilitasnya lebih halus. |
| `class_weight` | `"balanced"` | Kelas yang jarang diberi bobot lebih besar | Kelas Rendah jauh lebih banyak (53% di data sintetis, bisa >90% di data asli). Tanpa pembobotan, model cenderung selalu menebak "Rendah". Bobot dihitung sebagai `jumlah_data / (4 × jumlah_data_kelas_itu)`. Untuk peringatan bencana, **melewatkan kondisi Siaga jauh lebih berbahaya daripada alarm palsu**, jadi pembobotan ini sengaja menukar sedikit alarm palsu dengan lebih sedikit kejadian yang terlewat. |
| `n_jobs` | -1 | Pakai semua inti CPU | Training lebih cepat. |
| `random_state` | 42 | Benih acak tetap | Hasil sama setiap kali dijalankan, penting untuk penelitian yang bisa diulang. |
| `max_features` | (bawaan `"sqrt"`) | Jumlah fitur acak per percabangan | √7 ≈ 2–3 fitur, nilai standar yang membuat pohon-pohonnya beragam. |

Nilai-nilai ini ditentukan dengan pertimbangan di atas, **belum** dengan pencarian otomatis. Sebagai pengembangan, gunakan `GridSearchCV` atau `RandomizedSearchCV` dengan *cross-validation* untuk mencari kombinasi terbaik, lalu laporkan prosesnya di naskah.

### 5.8 Evaluasi: membaca hasil model

Setelah dilatih, model diuji dengan 20% data uji. Hasil model bawaan (data sintetis):

| Metrik | Nilai |
|---|---|
| Akurasi | **89,9%** |
| F1-score makro | **87,1%** |

| Kelas | Precision | Recall | F1 | Jumlah data uji |
|---|---|---|---|---|
| Rendah | 0,98 | 0,92 | 0,95 | 2137 |
| Sedang | 0,71 | 0,86 | 0,77 | 639 |
| Tinggi | 0,81 | 0,84 | 0,83 | 570 |
| Siaga Darurat | 0,95 | 0,92 | 0,93 | 654 |

**Arti setiap metrik:**
- **Akurasi**: persentase tebakan yang benar dari semua data uji.
- **Precision** (per kelas): dari semua yang ditebak "Siaga", berapa persen yang benar-benar Siaga? Precision rendah berarti banyak alarm palsu.
- **Recall** (per kelas): dari semua yang sebenarnya Siaga, berapa persen yang berhasil ditebak Siaga? Recall rendah berarti banyak kejadian terlewat. **Untuk peringatan dini, recall kelas Tinggi dan Siaga adalah yang paling penting.**
- **F1**: rata-rata harmonik precision dan recall, menyeimbangkan keduanya.
- **F1 makro**: rata-rata F1 keempat kelas dengan bobot sama, sehingga kelas yang jarang dihitung setara dengan kelas yang banyak.

**Kenapa akurasi saja tidak cukup?** Misalkan pada data asli 95% hari berlabel Rendah. Model "malas" yang selalu menjawab Rendah akan mendapat akurasi 95%, padahal tidak pernah memberi peringatan sama sekali. F1-makronya akan sangat rendah (±0,24) dan langsung membongkar masalahnya. Karena itu **laporkan F1 makro dan recall per kelas di naskah**, bukan hanya akurasi.

**Confusion matrix** (baris = kelas sebenarnya, kolom = tebakan):

```
                 Rendah  Sedang  Tinggi  Siaga
Rendah (asli)     1968     169       0      0
Sedang (asli)       34     547      58      0
Tinggi (asli)        0      57     479     34
Siaga  (asli)        0       0      53    601
```

Angka di diagonal adalah tebakan yang benar. Hal yang menggembirakan: **semua kesalahan hanya terjadi antar kelas bertetangga** (Rendah↔Sedang, Tinggi↔Siaga). Model tidak pernah menebak Rendah untuk kondisi Siaga atau sebaliknya. Artinya model memahami urutan tingkat risiko.

**Feature importance** (seberapa besar kontribusi tiap fitur dalam percabangan pohon):

| Fitur | Kepentingan |
|---|---|
| Titik panas ≤ 25 km | 32,4% |
| Hujan 7 hari | 18,0% |
| Kelembapan min | 14,3% |
| Suhu maks | 14,0% |
| Hari kering beruntun | 12,6% |
| Curah hujan hari ini | 5,2% |
| Angin maks | 3,5% |

Cara membacanya: fitur yang sering dipakai untuk memisahkan kelas dengan baik mendapat nilai tinggi. **Hati-hati:** urutan ini mencerminkan rumus data sintetis kita, bukan alam. Naskah menyebut "curah hujan harian dan kelembapan paling dominan". Klaim tersebut baru sah setelah model dilatih dengan data asli dan feature importance-nya dicek ulang. Kepentingan berbasis *impurity* (bawaan scikit-learn) juga bisa bias ke fitur bernilai banyak. Sebagai pembanding, pakai `sklearn.inspection.permutation_importance`.

Semua angka di atas disimpan di `models/metrics.json` dan ditampilkan di tab **Model AI** pada dashboard.

### 5.9 Dari probabilitas menjadi hasil di layar

Untuk setiap lokasi, `predict_proba` mengembalikan 4 angka yang jumlahnya 1. Setiap angka adalah rata-rata "suara" 200 pohon. Contoh untuk Palangka Raya:

```
Rendah 0,00   Sedang 0,26   Tinggi 0,60   Siaga 0,14
```

- **Level** = kelas dengan probabilitas tertinggi → **Tinggi**.
- **Keyakinan** = probabilitas kelas itu → **60%**.
- **Indeks risiko 0–100** = nilai harapan kelas dibagi 3, dikali 100:
  `(0×0,00 + 1×0,26 + 2×0,60 + 3×0,14) / 3 × 100 = 1,88 / 3 × 100 ≈ 62,7`

  Indeks ini membedakan "Tinggi yang hampir Siaga" dari "Tinggi yang hampir Sedang", walaupun levelnya sama. Indeks inilah yang menggerakkan gauge, tinggi batang prakiraan, dan kepekatan warna di peta.

**Prakiraan 6 hari ke depan:** fitur cuaca diambil dari prakiraan Open-Meteo. Titik panas masa depan tentu belum diketahui, jadi diasumsikan **sama dengan hari ini** (asumsi persistensi). Keterbatasan ini ditulis di dashboard dan di bagian 10.

---

## 6. Penjelasan Kode Baris per Baris: Machine Learning (`ml/`)

Format penjelasan: **Lnn** = baris ke-nn. Baris kosong dan baris yang hanya berisi tanda tutup kurung tidak dijelaskan.

### 6.1 `ml/synthetic_data.py`: membuat data latih sintetis

- **L1–13** Docstring: penjelasan isi file dan cara menjalankannya (`python -m ml.synthetic_data`).
- **L14** `import argparse`: untuk membaca argumen baris perintah seperti `--n 20000`.
- **L15** `from pathlib import Path`: untuk mengolah lokasi file dengan cara yang sama di Windows dan Linux.
- **L17** `import numpy as np`: pustaka hitung array. Semua 20.000 baris dihitung sekaligus (*vectorized*), jauh lebih cepat daripada `for`.
- **L18** `import pandas as pd`: pustaka tabel (DataFrame) untuk menyimpan hasil ke CSV.
- **L20** Mengambil daftar `FEATURES` dari `backend/features.py`, supaya urutan kolom data latih **sama persis** dengan yang dipakai backend saat prediksi.
- **L22** `ROOT`: folder utama proyek. `__file__` adalah file ini, `.parent.parent` naik dua tingkat (`ml/` → `hazewatch-ai/`).
- **L25** Fungsi `generate(n, seed)`: membuat `n` baris data. `seed` membuat hasil acak selalu sama.
- **L26** `rng = np.random.default_rng(seed)`: generator angka acak dengan benih tetap.
- **L29** `d = rng.beta(1.6, 1.9, n)`: tingkat kekeringan tersembunyi untuk setiap baris, bernilai 0–1. Distribusi Beta dipilih karena nilainya pasti di 0–1 dan bentuknya bisa diatur. Dengan parameter (1,6; 1,9), rata-ratanya 0,46, artinya hari basah sedikit lebih banyak.
- **L31** Suhu maks = 29 + 7·d, ditambah derau normal (simpangan 1,2 °C). Hari basah ±29 °C, hari sangat kering ±36 °C.
- **L32** Kelembapan min = 86 − 46·d ditambah derau (simpangan 6%), lalu dibatasi 20–100% dengan `np.clip`.
- **L34** Total hujan 7 hari dari distribusi Gamma (selalu positif dan miring ke kanan, cocok untuk hujan). Rata-ratanya ≈ 120·(1−d)² + 2 mm. Kuadrat membuat hujan turun drastis saat d mendekati 1.
- **L35** `rain_today`: True/False apakah hari ini hujan. Peluangnya 85% saat basah dan turun menjadi 10% saat d = 1.
- **L36** Kalau hujan, jumlahnya diambil dari distribusi eksponensial (banyak hujan kecil, sedikit hujan besar) dengan rata-rata 1,5× rata-rata harian minggu itu. Kalau tidak hujan, 0.
- **L37** Hujan < 0,2 mm dianggap 0 (di bawah batas ukur alat). Maksimum dibatasi 150 mm agar tidak ada nilai mustahil.
- **L38** Total 7 hari minimal sama dengan hujan hari ini (logis, karena hari ini termasuk 7 hari itu), dan maksimal 400 mm.
- **L40** Rata-rata panjang kemarau = 1 + 25·d²: sekitar 1 hari saat basah, hingga 26 hari saat sangat kering.
- **L41** Kalau hari ini hujan ≥ 1 mm, hitungan hari kering = 0. Kalau tidak, diambil dari distribusi geometrik (jumlah hari sampai hujan berikutnya).
- **L43** Kalau hujan 7 hari > 25 mm, hari kering beruntun paling banyak 3. Tidak masuk akal ada 20 hari kering padahal minggu ini hujan banyak. Baris ini menjaga konsistensi antar fitur.
- **L44** Hari kering dibatasi 60 hari (kemarau Kalimantan jarang lebih dari ±2 bulan tanpa hujan sama sekali).
- **L46** Angin maks = 8 + (0–14 acak) + 6·d + derau, dibatasi 2–45 km/jam.
- **L49–53** Mengubah setiap kondisi menjadi "sub-skor bahaya" 0–1:
  - `s_temp`: 28 °C → 0, 37 °C → 1
  - `s_rh`: kelembapan 85% → 0, 30% → 1 (makin kering makin bahaya)
  - `s_p7`: `exp(-hujan7/35)`, yaitu 1 saat tidak hujan dan menurun eksponensial. Hujan 35 mm membuatnya tinggal 0,37.
  - `s_dry`: 0 hari → 0, 20 hari atau lebih → 1
  - `s_wind`: 5 km/jam → 0, 35 km/jam → 1
- **L54** Skor gabungan berbobot (total bobot = 1,0). Alasan bobotnya dijelaskan di bagian 5.4.
- **L55** Penalti hujan hari ini: −0,12 jika > 5 mm, tambahan −0,08 jika > 20 mm.
- **L58** Rata-rata jumlah titik panas `λ = 0,03 + 45·skor⁴`. Skor 0,3 → ±0,4 titik, skor 0,6 → ±5,9 titik, skor 0,8 → ±18 titik.
- **L59** Jumlah titik panas diambil dari distribusi Poisson (distribusi standar untuk "jumlah kejadian").
- **L60** Titik panas menambah skor maksimal 0,18. `log1p` membuat penambahan melambat: dari 0 ke 5 titik berpengaruh besar, dari 25 ke 30 titik kecil.
- **L62** Derau acak N(0; 0,035) untuk faktor yang tidak diukur. Inilah yang membuat akurasi tidak bisa 100%.
- **L64–65** `np.digitize`: skor < 0,38 → 0, 0,38–0,53 → 1, 0,53–0,70 → 2, ≥ 0,70 → 3.
- **L67–76** Menyusun DataFrame dan membulatkan angka seperti data asli (suhu 1 desimal, kelembapan bulat, dst).
- **L77** Mengembalikan kolom dengan urutan `FEATURES` + `risk`.
- **L80** `if __name__ == "__main__":` Bagian bawah ini hanya berjalan kalau file dijalankan langsung, tidak saat di-*import* oleh `train_model.py`.
- **L81–84** Membaca argumen `--n` (jumlah baris, bawaan 20.000) dan `--out` (lokasi CSV).
- **L85–87** Membuat data, membuat folder `data/` jika belum ada, lalu menyimpan CSV.
- **L88–89** Menampilkan jumlah baris dan sebaran kelas.

### 6.2 `ml/train_model.py`: melatih dan mengevaluasi model

- **L1–11** Docstring: cara pakai dan file keluaran.
- **L12–15** Pustaka standar Python: argumen, JSON, waktu, dan path.
- **L17** `joblib`: menyimpan atau memuat objek Python besar (model) ke file `.pkl` secara efisien.
- **L18–20** numpy, pandas, dan `sklearn` (dipakai untuk mencatat versinya).
- **L21** `RandomForestClassifier`: algoritma utamanya.
- **L22** Fungsi metrik evaluasi: akurasi, laporan per kelas, confusion matrix, F1.
- **L23** `train_test_split`: membagi data 80:20.
- **L25** Daftar fitur dan nama kelas dari backend (satu sumber kebenaran).
- **L27–31** Lokasi file: model, metrik, data asli, dan data sintetis.
- **L34** `pick_dataset(path)`: memilih dataset dengan urutan prioritas berikut:
  - **L35–36** jika pengguna memberi `--data file.csv`, pakai file itu;
  - **L37–38** jika `data/training_data_real.csv` ada, pakai **data asli**;
  - **L39–42** jika data sintetis belum ada, buat dulu dengan `generate()`;
  - **L43** pakai data sintetis.
- **L46** `train(...)`: fungsi utama training. Parameter `split` bernilai `"random"` atau `"time"`.
- **L47** Memuat dataset.
- **L50** Mencatat jumlah baris sebelum dibersihkan (untuk laporan).
- **L51** `dropna`: buang baris yang punya nilai kosong di kolom fitur atau label.
- **L52** Hanya simpan baris dengan label 0, 1, 2, atau 3.
- **L53** `X` = matriks fitur (jumlah_baris × 7) bertipe float.
- **L54** `y` = vektor label (bilangan bulat).
- **L55–56** Komentar: tidak ada normalisasi karena Random Forest tidak membutuhkannya (lihat 5.5).
- **L59–64** **Split berdasarkan waktu** (jika `--split time` dan ada kolom `date`):
  - **L61** `argsort` tanggal: urutan indeks dari tanggal terlama ke terbaru (`stable` menjaga urutan untuk tanggal yang sama);
  - **L62** titik potong pada 80%;
  - **L63–64** 80% pertama (lama) untuk latih, 20% terakhir (baru) untuk uji.
- **L65–68** **Split acak** (bawaan): `test_size=0.2` → 20% uji, `stratify=y` menjaga proporsi kelas, `random_state` membuat hasilnya bisa diulang.
- **L70–77** Membuat model dengan hyperparameter (penjelasan lengkap di 5.7).
- **L78** `model.fit(X_tr, y_tr)`: **proses training**. Di sini 200 pohon dibangun dari data latih.
- **L80** Memprediksi data uji yang belum pernah dilihat model.
- **L81** Menghitung akurasi.
- **L82** Nama kelas dalam bahasa Indonesia untuk laporan.
- **L83–84** Laporan precision, recall, dan F1 per kelas dalam bentuk dictionary. `zero_division=0` mencegah error kalau ada kelas yang tidak pernah ditebak.
- **L85** Confusion matrix 4×4.
- **L86–89** Mengambil `feature_importances_` dari model, memasangkannya dengan nama fitur, lalu mengurutkan dari yang terbesar.
- **L91–108** Mengumpulkan semua hasil ke dictionary `metrics`: waktu training, nama dataset, apakah sintetis, jumlah baris, ukuran latih/uji, jenis split, akurasi, F1 makro, hasil per kelas, confusion matrix, feature importance, deskripsi model, versi scikit-learn, dan daftar fitur.
- **L110** Membuat folder `models/` jika belum ada.
- **L111** Menyimpan model **bersama daftar fiturnya** ke `.pkl`. `compress=3` mengecilkan ukuran file. Daftar fitur ikut disimpan supaya backend bisa memeriksa bahwa urutannya cocok.
- **L112** Menyimpan metrik ke `metrics.json` (dibaca backend untuk tab Model AI).
- **L114–126** Jika `verbose`, cetak ringkasan ke terminal.
- **L127** Mengembalikan metrik (dipakai backend saat melatih ulang otomatis).
- **L130–137** Membaca argumen `--data`, `--seed`, dan `--split`, lalu memanggil `train()`.

### 6.3 `ml/build_real_dataset.py`: membuat data latih asli

- **L1–21** Docstring: cara pembuatan fitur dan label, serta cara pakainya.
- **L23–34** Import pustaka. `httpx` dipakai untuk memanggil API lewat internet.
- **L36–37** `ROOT` dan menambahkan folder proyek ke `sys.path` agar `backend.*` bisa di-*import* walaupun file dijalankan dari lokasi lain.
- **L39–40** Mengambil daftar fitur, radius 25 km, batas wilayah, dan fungsi grid dari backend, supaya data latih memakai definisi yang **sama persis** dengan aplikasi.
- **L42** URL arsip cuaca historis Open-Meteo (berbeda dari URL prakiraan).
- **L43** URL API area NASA FIRMS.
- **L44** Variabel cuaca harian yang diminta (sama dengan backend).
- **L47–53** `load_env()`: membaca `.env` (untuk `FIRMS_MAP_KEY`) tanpa pustaka tambahan. Setiap baris `KUNCI=nilai` dimasukkan ke environment, kecuali baris komentar `#`.
- **L56** `get_with_retry`: memanggil URL dan mencoba ulang hingga 5 kali bila gagal.
  - **L60–61** Status 429 (*too many requests*, kena batas kuota) dianggap gagal.
  - **L62** Status error lainnya (4xx/5xx) juga dianggap gagal.
  - **L65–67** Menunggu 5, 10, 15, … detik sebelum mencoba lagi (*backoff*), supaya tidak membebani server.
  - **L68** Setelah 5 kali tetap gagal, program berhenti dengan pesan jelas.
- **L72** `fetch_weather`: mengambil cuaca historis untuk semua titik grid.
- **L75** Tanggal mulai dimundurkan 31 hari supaya `precip_7d` dan `dry_days` di hari pertama periode sudah benar (butuh riwayat sebelumnya).
- **L77–78** Memproses 20 titik per permintaan. Open-Meteo menerima banyak titik sekaligus, tetapi data 5 tahun cukup besar, jadi dipecah.
- **L80–85** Memanggil API dengan koordinat dipisah koma, rentang tanggal, variabel harian, zona waktu WIB, dan satuan angin km/jam.
- **L86–88** Jika hanya satu titik, API mengembalikan objek, bukan list. Hasilnya diseragamkan menjadi list.
- **L89–92** Untuk setiap titik, ubah data harian menjadi DataFrame dan ganti nama kolom menjadi nama fitur.
- **L93–94** Kolom tanggal dijadikan indeks tabel.
- **L95** Hujan kosong dianggap 0.
- **L96** `rolling(7).sum()`: jumlah hujan 7 hari terakhir untuk setiap tanggal.
- **L97–102** Menghitung hari kering beruntun. Hitungan bertambah 1 tiap hari dengan hujan < 1 mm dan kembali ke 0 saat hujan.
- **L103** Menyimpan tabel per titik.
- **L104** Jeda 1 detik antar permintaan (sopan terhadap API gratis).
- **L109** `fetch_hotspots`: mengunduh semua titik panas Kalimantan untuk seluruh periode.
- **L111–113** Batas wilayah, serta rentang tanggal dari 2 hari sebelum mulai (untuk fitur 48 jam) sampai 10 hari setelah akhir (untuk label masa depan).
- **L116–127** FIRMS hanya melayani maksimal 5 hari per permintaan, jadi diambil per jendela 5 hari sampai seluruh periode tercakup.
- **L118** Format URL FIRMS: `/csv/KUNCI/SUMBER/barat,selatan,timur,utara/JUMLAH_HARI/TANGGAL`.
- **L121–123** Kalau baris pertama bukan header CSV (berisi "latitude"), berarti FIRMS mengirim pesan error (misalnya kunci salah), jadi program berhenti dan menampilkan pesannya.
- **L124–125** Membaca setiap baris CSV dan menyimpan lintang, bujur, dan tanggal.
- **L129–131** Mengubah ke DataFrame dengan kolom tanggal bertipe `date`.
- **L134** `daily_counts`: membuat tabel `counts[titik, hari]` = jumlah titik panas ≤ 25 km dari titik grid pada hari itu.
- **L136** Koordinat titik grid diubah ke radian (dibutuhkan rumus haversine).
- **L137** Peta tanggal → nomor kolom.
- **L139** Memproses titik panas per hari (`groupby`).
- **L142–146** Rumus **haversine** versi matriks: menghitung jarak **semua** titik grid ke **semua** titik panas hari itu sekaligus (matriks P×H) dengan *broadcasting* numpy (`[None, :]` dan `[:, None]`). Jauh lebih cepat daripada dua `for` bersarang.
- **L147** Menghitung jarak ≤ 25 km per titik grid.
- **L152** `build(...)`: fungsi utama.
- **L153–156** Memuat `.env`. Jika `FIRMS_MAP_KEY` kosong, berhenti dengan pesan.
- **L157–158** Membuat titik grid (sama dengan backend).
- **L160–162** Satu koneksi HTTP dipakai bersama untuk semua unduhan (lebih efisien).
- **L164–166** Daftar semua tanggal dari (mulai − 2 hari) sampai (akhir + horizon).
- **L167** Menghitung tabel jumlah titik panas.
- **L168** Ambang label, bawaan (1, 3, 10).
- **L171–172** Indeks hari pertama dan terakhir yang boleh dipakai (harus ada 2 hari riwayat dan `horizon` hari ke depan).
- **L173–176** Mengulang setiap titik grid dan setiap hari.
- **L177–181** Melewati hari tanpa data cuaca atau dengan suhu, kelembapan, atau angin kosong.
- **L182** **Fitur** `hotspots_25km` = titik panas pada hari kemarin + hari ini (48 jam).
- **L183** **Masa depan** = titik panas pada `horizon` hari berikutnya.
- **L184** **Label** dari jumlah titik panas masa depan dengan ambang (lihat 5.4 B).
- **L185–196** Menyimpan satu baris: tanggal, koordinat, 7 fitur, jumlah titik panas masa depan (untuk analisis), dan label.
- **L197–203** Menyimpan CSV, menampilkan sebaran kelas, dan menyarankan langkah berikutnya.
- **L206–219** Argumen baris perintah: periode, jarak grid, sumber satelit (`VIIRS_SNPP_SP` = arsip standar yang sudah diproses ulang dan lebih akurat untuk data lama), horizon, ambang, dan lokasi output.

---

## 7. Penjelasan Kode Baris per Baris: Backend (`backend/`)

### 7.1 `backend/features.py`: definisi bersama

File kecil ini adalah **satu sumber kebenaran**: training, backend, dan frontend semuanya merujuk ke sini, sehingga tidak ada urutan fitur yang berbeda-beda.

- **L1** Docstring.
- **L4–12** `FEATURES`: daftar 7 nama fitur. **Urutannya penting**, karena model menerima angka tanpa nama kolom, jadi kolom ke-1 harus selalu suhu, ke-2 kelembapan, dan seterusnya. Komentar di tiap baris menjelaskan arti dan sumbernya.
- **L14–22** `FEATURE_INFO`: label bahasa Indonesia dan satuan setiap fitur, dikirim ke frontend untuk ditampilkan.
- **L24–29** `RISK_LEVELS`: 4 kelas risiko dengan nama Indonesia, nama Inggris, dan warna (hijau, kuning, oranye, merah).
- **L31** `HOTSPOT_RADIUS_KM = 25.0`: radius penghitungan titik panas, dipakai baik saat training data asli maupun saat prediksi.

### 7.2 `backend/geo.py`: geografi

- **L2** `import math`: fungsi trigonometri.
- **L6–16** `KALIMANTAN_POLYGON`: 41 titik (bujur, lintang) yang membentuk garis batas Kalimantan Indonesia yang disederhanakan, berurutan searah jarum jam mulai dari Tanjung Datu (ujung barat laut). Akurasinya ±10–30 km. Cukup untuk menentukan titik grid mana yang di daratan, tetapi bukan peta resmi.
- **L19** `KALIMANTAN_BBOX`: kotak pembatas (barat, selatan, timur, utara) untuk meminta data FIRMS satu wilayah sekaligus.
- **L22–34** `point_in_polygon`: algoritma **ray casting** untuk mengecek apakah sebuah titik ada di dalam poligon. Idenya: tarik garis lurus dari titik ke arah timur, lalu hitung berapa kali garis itu memotong tepi poligon. Ganjil berarti di dalam, genap berarti di luar.
  - **L23** awalnya dianggap di luar;
  - **L25–26** periksa setiap sisi poligon (dari titik `j` ke titik `i`);
  - **L29** apakah sisi ini melintasi garis lintang titik yang dicek (satu ujung di atas, satu di bawah)?
  - **L30** hitung bujur tempat sisi itu memotong garis lintang tersebut;
  - **L31–32** kalau perpotongannya di sebelah timur titik, garis memotong sisi ini, jadi status dalam/luar dibalik;
  - **L33** geser ke sisi berikutnya;
  - **L34** hasil akhir.
- **L37–38** `in_kalimantan(lat, lon)`: pembungkus dengan urutan argumen (lintang, bujur) yang lebih umum dipakai.
- **L41–53** `analysis_grid(step)`: membuat grid titik setiap `step` derajat.
  - **L43** ambil batas kotak;
  - **L45** mulai setengah langkah dari tepi selatan (titik berada di tengah sel);
  - **L46–52** dua perulangan, lintang lalu bujur. Hanya titik yang ada di dalam poligon Kalimantan yang disimpan;
  - **L50** koordinat dibulatkan 3 desimal (±100 m).
- **L56–62** `haversine_km`: rumus **haversine**, jarak terpendek antara dua titik di permukaan bola (bumi, jari-jari 6371 km). Rumus jarak lurus biasa (Pythagoras) tidak tepat untuk koordinat lintang/bujur.
- **L65–75** `count_hotspots_near`: menghitung titik panas dalam radius tertentu.
  - **L68** batas kasar dalam derajat (25 km ≈ 0,25°, ditambah 0,05° sebagai cadangan);
  - **L71–72** titik yang jelas terlalu jauh dilewati tanpa menghitung haversine (optimasi, karena haversine lebih mahal);
  - **L73–74** sisanya dihitung jarak tepatnya.

### 7.3 `backend/predictor.py`: memuat model dan memprediksi

- **L2–5** Pustaka standar: JSON, log, peringatan, path.
- **L7–8** `joblib` untuk memuat `.pkl`, `numpy` untuk matriks.
- **L10** Daftar fitur dan kelas.
- **L12** Logger bernama `hazewatch.predictor` agar pesan di terminal jelas asalnya.
- **L13–15** Lokasi file model dan metrik.
- **L18** Kelas `Predictor`: membungkus model agar bagian lain tidak perlu tahu detail scikit-learn.
- **L19–22** Konstruktor: siapkan atribut lalu langsung `load()`.
- **L24–42** `load()`: memuat model dengan mekanisme **perbaikan otomatis**:
  - **L26–31** Peringatan `InconsistentVersionWarning` diubah menjadi error. Peringatan ini muncul kalau `.pkl` dibuat dengan versi scikit-learn yang berbeda dari yang terpasang. Model dari versi lain bisa berperilaku salah tanpa terlihat, jadi lebih aman dilatih ulang. Blok `try/except ImportError` menjaga kompatibilitas dengan scikit-learn lama yang belum punya kelas peringatan itu.
  - **L32** Memuat file `.pkl`.
  - **L33–34** Kalau daftar fitur yang tersimpan berbeda dengan `FEATURES` sekarang (misalnya kode diubah), model dianggap tidak cocok.
  - **L35** Model siap.
  - **L36–40** Jika ada masalah apa pun (file hilang, versi beda, fitur beda): tulis peringatan, latih ulang dengan `train()`, lalu muat hasilnya. Aplikasi jadi selalu bisa berjalan.
  - **L41** Memuat `metrics.json`.
  - **L42** Mencatat akurasi ke log.
- **L44–66** `predict_rows(rows)`: prediksi banyak baris sekaligus (lebih cepat daripada satu per satu).
  - **L45–46** Kalau tidak ada baris, kembalikan list kosong.
  - **L47** Menyusun matriks `X` sesuai urutan `FEATURES`.
  - **L48** `predict_proba`: probabilitas tiap kelas untuk setiap baris (rata-rata 200 pohon).
  - **L49** `classes_`: kelas yang dikenal model, sesuai urutan kolom `proba`.
  - **L52–54** Memastikan hasilnya selalu 4 angka. Kalau suatu kelas tidak ada di data latih, probabilitasnya diisi 0 agar frontend tidak error.
  - **L55** `level` = indeks probabilitas terbesar (*argmax*).
  - **L56–65** Menyusun hasil: level, nama, warna, keyakinan, probabilitas keempat kelas, dan `risk_index` (rumus di 5.9).
- **L68–69** `predict_one`: versi satu baris, dipakai oleh fitur simulasi.

### 7.4 `backend/sources.py`: pengambilan data terbuka

- **L1–5** Docstring, termasuk penjelasan mode DEMO.
- **L7–15** Pustaka standar: CSV, hash, I/O, log, matematika, environment, acak, waktu, tanggal.
- **L17** `httpx`: klien HTTP yang mendukung `async` (tidak memblokir server saat menunggu API).
- **L19–20** Fungsi geografi dan radius.
- **L24** URL Open-Meteo, bisa diganti lewat environment (misalnya untuk server Open-Meteo sendiri).
- **L25–27** URL, kunci, dan sumber sensor NASA FIRMS. `.strip()` membuang spasi tak sengaja di `.env`.
- **L28** `FORCE_DEMO`: jika `HAZEWATCH_DEMO=1`, selalu pakai data demo (berguna untuk presentasi tanpa internet).
- **L29** Batas waktu: 25 detik total, 8 detik untuk terhubung.
- **L31** `PAST_DAYS = 31`: meminta 31 hari ke belakang agar `precip_7d` dan `dry_days` bisa dihitung (hari kering beruntun bisa panjang).
- **L32** `FORECAST_DAYS = 7`: hari ini + 6 hari ke depan.
- **L33** Variabel cuaca harian yang diminta.
- **L35** `_cache`: penyimpanan sementara di memori. Kuncinya teks, nilainya (waktu simpan, data).
- **L38–42** `_cached(key, ttl)`: kembalikan data dari cache jika umurnya < `ttl` detik.
- **L45–47** `_store`: simpan ke cache sekaligus kembalikan nilainya.
  - **Kenapa ada cache?** Cuaca harian tidak berubah tiap menit. Open-Meteo gratis tetapi berkuota, dan menghitung 117 titik setiap kali halaman dibuka itu boros. Cuaca disimpan 1 jam, titik panas 30 menit.
- **L53–78** `_derive_daily_features(daily)`: mengubah data harian mentah menjadi baris fitur.
  - **L55–59** Mengambil deret tanggal, suhu, kelembapan, hujan (kosong → 0), dan angin.
  - **L61** Mulai dari indeks `PAST_DAYS` (= hari ini). Hari-hari sebelumnya hanya dipakai sebagai riwayat.
  - **L62–63** Lewati hari dengan data penting kosong (sama seperti saat training).
  - **L64–68** Hitung hari kering beruntun: mundur dari hari ini selama hujan < 1 mm.
  - **L69–77** Susun baris: tanggal, 4 fitur cuaca (dibulatkan), jumlah hujan 7 hari (hari ini dan 6 hari sebelumnya), dan hari kering.
- **L81–111** `fetch_weather(points)`: cuaca untuk banyak titik.
  - **L83** Lewati API jika mode demo dipaksa.
  - **L84** Kunci cache = hash MD5 dari daftar titik (daftar titik yang sama → kunci sama).
  - **L85–87** Kalau ada di cache, langsung kembalikan.
  - **L90** Membuka koneksi HTTP async.
  - **L91–92** Maksimal 100 titik per permintaan (batas panjang URL yang aman).
  - **L93–101** Parameter API: koordinat dipisah koma, variabel, 31 hari lalu, 7 hari ke depan, zona WIB, satuan km/jam.
  - **L102–103** Kirim permintaan. `raise_for_status` mengubah status error menjadi exception.
  - **L104–106** Satu titik → objek, banyak titik → list. Diseragamkan menjadi list.
  - **L107** Turunkan fitur untuk setiap titik.
  - **L108** Simpan ke cache dan kembalikan dengan mode `"live"`.
  - **L109–110** Jika gagal apa pun (tidak ada internet, server bermasalah), catat peringatan, lalu
  - **L111** pakai cuaca demo dengan mode `"demo"`. **Aplikasi tidak pernah mati hanya karena API bermasalah**, dan label LIVE/DEMO di dashboard selalu jujur menunjukkan sumbernya.
- **L114–142** `_demo_weather(lat, lon)`: cuaca simulasi yang masuk akal.
  - **L117–118** Benih acak dari koordinat + tanggal, sehingga lokasi yang sama di hari yang sama selalu menghasilkan data yang sama (tidak berubah-ubah saat halaman di-*refresh*).
  - **L120–121** Pola musiman dengan kosinus: paling kering sekitar hari ke-260 (pertengahan September), sesuai puncak musim kebakaran Kalimantan.
  - **L122** Pola spasial: wilayah selatan dan tengah (sabuk gambut Kalteng–Kalsel) dibuat lebih kering.
  - **L123** Tingkat kering dasar lokasi itu.
  - **L124–141** Membuat 7 hari cuaca dengan rumus yang mirip data sintetis training.
- **L148–179** `fetch_hotspots(days)`: titik panas NASA FIRMS.
  - **L149** Jumlah hari dibatasi 1–5 (batas API FIRMS).
  - **L150** Hanya memanggil API jika ada MAP_KEY.
  - **L151–154** Cek cache 30 menit.
  - **L155–156** Susun URL area Kalimantan.
  - **L158–160** Unduh CSV.
  - **L162–163** Validasi: FIRMS mengirim pesan teks (bukan CSV) jika kunci salah atau kuota habis.
  - **L165–175** Ubah setiap baris CSV menjadi dictionary: koordinat, tanggal dan jam akuisisi (UTC), tingkat keyakinan, FRP (*Fire Radiative Power*, kekuatan radiasi api dalam MW), satelit, dan siang/malam.
  - **L176** Simpan ke cache.
  - **L177–179** Jika gagal, pakai titik panas demo.
- **L183–191** `_PEAT_AREAS`: 7 area rawan kebakaran gambut yang dikenal (Pulang Pisau, eks-PLG Kapuas, Ketapang, Kubu Raya, Banjar, Kotawaringin Timur, Kutai Kartanegara) dengan bobot kerawanan, khusus untuk data demo.
- **L194–214** `_demo_hotspots`: menyebar titik panas acak di sekitar area tersebut. Jumlahnya mengikuti musim (lebih banyak saat kemarau).
- **L217–218** `hotspots_near`: pembungkus `count_hotspots_near` dengan radius 25 km.
- **L221–222** `now_iso`: waktu sekarang (UTC) dalam format standar ISO 8601.

### 7.5 `backend/main.py`: server REST API

- **L1–7** Docstring dan cara menjalankan.
- **L8–10** Pustaka standar.
- **L12** `ROOT`: folder proyek.
- **L15–21** Pembaca `.env` sederhana: setiap baris `KUNCI=nilai` (bukan komentar) dimasukkan ke environment. `setdefault` berarti environment variable yang sudah diset dari luar **tidak** ditimpa. Langkah ini harus dilakukan **sebelum** meng-*import* `sources.py` karena `sources.py` membaca environment saat di-*import*.
- **L23** FastAPI: kelas aplikasi, `HTTPException` untuk mengembalikan error, `Query` untuk validasi parameter URL.
- **L24** `CORSMiddleware`: mengizinkan halaman dari domain lain memanggil API.
- **L25** `StaticFiles`: menyajikan file frontend.
- **L26** Pydantic: validasi isi JSON yang dikirim pengguna.
- **L28–31** Modul internal. Komentar `# noqa: E402` memberi tahu *linter* bahwa import setelah kode memang disengaja.
- **L33** Format log: waktu, level, nama modul, pesan.
- **L35–40** Membuat aplikasi FastAPI dengan judul, deskripsi, dan versi. Ini otomatis menghasilkan dokumentasi interaktif di `/docs`.
- **L41** Mengizinkan CORS dari mana saja (aman karena API hanya-baca dan tidak memakai login).
- **L43** **Memuat model sekali saja saat server menyala**, bukan setiap permintaan, supaya prediksi cepat.
- **L44** Membuat grid analisis (bawaan 0,6°, bisa diubah dengan `GRID_STEP` di `.env`).
- **L47–65** `GET /api/status`: informasi awal untuk frontend, yaitu ringkasan model (akurasi, F1, dataset, sintetis atau tidak), apakah kunci FIRMS terpasang, jumlah titik grid, definisi kelas, definisi fitur, dan garis batas Kalimantan (urutannya dibalik menjadi [lat, lon] sesuai format Leaflet).
- **L68–70** `GET /api/model`: seluruh isi `metrics.json`.
- **L73–77** `GET /api/hotspots?days=2`: titik panas. `Query(2, ge=1, le=5)` = bawaan 2, minimal 1, maksimal 5. Nilai di luar rentang otomatis ditolak dengan error 422.
- **L80–101** `GET /api/predict?lat=..&lon=..`: prediksi satu lokasi.
  - **L81** `Query(...)` = wajib diisi. Lintang dibatasi −90..90 dan bujur −180..180.
  - **L83–84** Cuaca untuk satu titik (7 hari).
  - **L85–86** Kalau tidak ada data, kembalikan error 502.
  - **L87–88** Ambil titik panas, lalu hitung yang ≤ 25 km.
  - **L90** Setiap hari diberi jumlah titik panas yang sama (asumsi persistensi). Sintaks `{**d, ...}` artinya salin dictionary `d` lalu tambahkan kunci baru.
  - **L91** Prediksi ketujuh hari sekaligus.
  - **L92** Titik panas dalam kotak ±0,5° untuk ditampilkan.
  - **L93–101** Respons JSON: lokasi (beserta status di dalam Kalimantan atau tidak), hasil hari ini, prakiraan 7 hari, titik panas terdekat (maks 200), mode data, dan waktu pembaruan.
- **L104–124** `GET /api/risk-grid?day=0..6`: peta risiko seluruh Kalimantan.
  - **L107–108** Cuaca semua titik grid dan titik panas.
  - **L110–115** Untuk setiap titik grid: ambil cuaca hari ke-`day` dan hitung titik panas di sekitarnya.
  - **L116** Prediksi semua titik dalam satu panggilan.
  - **L117–120** Susun data per sel.
  - **L121** Ringkasan: jumlah sel per kelas.
  - **L122–124** Respons JSON.
- **L127–134** `ManualInput`: skema Pydantic untuk simulasi. Setiap fitur punya batas wajar (misalnya suhu 10–50 °C, kelembapan 0–100%). Input di luar batas otomatis ditolak, sehingga model tidak menerima nilai mustahil.
- **L137–141** `POST /api/predict/manual`: prediksi dari input pengguna.
- **L145** Menyajikan folder `frontend/` di alamat `/`, dengan `html=True` agar `/` membuka `index.html`. Baris ini diletakkan **paling akhir** supaya rute `/api/...` di atas diproses lebih dulu.

---

## 8. Penjelasan Kode: Frontend (`frontend/`)

Frontend tidak berisi logika AI. Tugasnya hanya **meminta data ke backend lalu menampilkannya**. Karena itu `app.js` dijelaskan per fungsi (dengan nomor baris), sedangkan `index.html` dan `style.css` dijelaskan per bagian, karena sebagian besar isinya struktur dan gaya tampilan.

### 8.1 `frontend/index.html`: kerangka halaman

| Bagian | Isi |
|---|---|
| `<head>` | Judul halaman, CSS Leaflet (disimpan lokal di `vendor/` agar tidak bergantung CDN), font Space Grotesk dan JetBrains Mono dari Google Fonts, `style.css`. |
| `<header class="topbar">` | Logo api (SVG dengan gradasi), nama aplikasi, **jam WIB** langsung (`#clock`), dan 3 *chip* status: Cuaca LIVE/DEMO, FIRMS LIVE/DEMO, akurasi model. |
| `<section class="map-wrap">` | Area peta: `#map` (tempat Leaflet menggambar), `.vignette` (bayangan tepi), panel **HUD** 4 statistik, panel **timeline** (tombol ▶, 7 tombol hari, 2 sakelar lapisan), **legenda** gradasi warna, dan indikator *loading*. |
| `<aside class="sidebar">` | 4 tab: **Lokasi** (keadaan kosong dengan animasi radar + tombol kota cepat, lalu hasil: gauge, probabilitas, grafik 7 hari, kartu kondisi, rekomendasi), **Ringkasan** (donut, daftar wilayah rawan, info FIRMS), **Simulasi** (preset, gauge, slider), **Model AI**. |
| Akhir `<body>` | Memuat `leaflet.js` lalu `app.js`. Diletakkan di akhir agar seluruh elemen HTML sudah ada saat skrip berjalan. |

Elemen yang perlu diisi oleh JavaScript diberi `id` (misalnya `#risk-name`, `#forecast`) supaya mudah ditemukan dengan `$("#id")`.

### 8.2 `frontend/style.css`: tampilan

| Baris | Bagian | Penjelasan |
|---|---|---|
| 1–17 | `:root` | **Variabel warna** tema gelap: latar, panel, teks, aksen oranye-merah, cyan, serta 4 warna risiko `--r0..--r3`. Mengubah satu variabel di sini mengubah seluruh aplikasi. |
| 18–35 | Dasar | Font, `body` sebagai *flexbox* kolom (header di atas, isi mengisi sisa layar), gaya judul kecil `h3` dengan garis gradasi. |
| 36–77 | Top bar | Header dengan garis bawah bergradasi, logo dengan animasi `flicker` (api bergoyang), jam dengan titik merah berkedip (`blink`), chip status dengan titik berpendar hijau (LIVE) atau kuning (DEMO). |
| 78–97 | Layout | *CSS Grid* dua kolom: peta fleksibel + sidebar 410 px. Di layar < 960 px berubah menjadi satu kolom (peta di atas, sidebar di bawah) agar nyaman di HP. |
| 98–118 | Leaflet gelap | Kontrol zoom, tooltip, dan popup Leaflet dibuat gelap. `.leaflet-heat-pane` diberi `filter: blur(...)` dan `mix-blend-mode: screen`, inilah yang mengubah kotak-kotak grid menjadi **peta panas yang halus dan bercahaya**. |
| 119–140 | Penanda | `.fire` = titik api (inti putih-kuning-merah + cincin yang memancar dengan animasi `ping`). `.target` = penanda lokasi terpilih (cincin cyan berdenyut + garis bidik). |
| 141–208 | Panel kaca | `.glass` = efek kaca buram (`backdrop-filter: blur`). Berisi gaya HUD statistik, panel timeline, tombol ▶ bulat bergradasi, tombol hari (yang aktif berpendar oranye), sakelar *toggle*, legenda, dan *spinner loading*. |
| 209–227 | Tab | Tombol tab dan `.tab-ink`, garis bawah berpendar yang meluncur ke tab aktif. Isi tab muncul dengan animasi `fadeUp`. |
| 228–248 | Keadaan kosong | Animasi **radar** (lingkaran konsentris + sapuan berputar `conic-gradient`) dan tombol kota cepat. |
| 249–305 | Hasil lokasi | Kartu gauge. Warnanya diambil dari variabel `--c` yang diatur JavaScript sesuai level risiko, dicampur dengan `color-mix`. Kelas `.lvl3` membuat kartu berdenyut seperti alarm saat Siaga Darurat. Juga gaya bar probabilitas, grafik batang 7 hari, kartu kondisi, dan kotak rekomendasi. |
| 306–326 | Ringkasan | Donut, daftar kelas, daftar wilayah rawan bernomor (`counter`). |
| 327–340 | Simulasi | Slider kustom dengan kenop putih berpendar oranye. |
| 341–353 | Model AI | Kartu metrik, confusion matrix sebagai *grid*, kotak peringatan data sintetis. |

### 8.3 `frontend/app.js`: logika dashboard

#### Konstanta dan utilitas (L1–51)
- **L2** `API`: alamat backend. Kosong berarti server yang sama dengan halaman.
- **L3–4** Warna dan nama 4 kelas (urutan 0–3).
- **L5** Singkatan hari Indonesia. Urutannya mengikuti `Date.getDay()` yang dimulai dari Minggu.
- **L6** Ikon emoji per fitur.
- **L7** `GRID_STEP = 0.6`: harus sama dengan backend agar kotak sel di peta pas.
- **L8** `MAX_ANIMATED_HOTSPOTS = 400`: di atas jumlah ini, titik api digambar sebagai titik biasa tanpa animasi. Saat musim kebakaran FIRMS bisa mengirim ribuan titik, dan ribuan animasi CSS akan membuat browser lambat.
- **L10–15** Variabel keadaan (*state*): definisi fitur, cache peta per hari (`grids`), hari yang sedang tampil, daftar titik panas, lokasi terpilih, dan timer pemutaran.
- **L17** `$`: singkatan `document.querySelector`.
- **L18** `fmt`: format angka gaya Indonesia (koma desimal, titik ribuan).
- **L19** `sleep`: jeda dalam bentuk Promise.
- **L21–25** `api(path)`: memanggil backend dan melempar error jika status HTTP gagal.
- **L26–29** `loading(on, text)`: tampilkan atau sembunyikan indikator memuat.
- **L30** `dayDate(d)`: tanggal hari ini + d hari.
- **L33–44** `countUp`: animasi angka yang bertambah dari nilai lama ke nilai baru selama 0,9 detik. Memakai `requestAnimationFrame` (sinkron dengan layar) dan kurva *ease-out cubic* `1−(1−k)³` (cepat di awal, melambat di akhir).
- **L47–51** Jam WIB diperbarui setiap detik (`timeZone: "Asia/Jakarta"`).

#### Peta (L54–108)
- **L54** Membuat peta Leaflet di `#map`, berpusat di Kalimantan, zoom 6. `zoomSnap: 0.25` memungkinkan zoom pecahan agar `fitBounds` lebih pas.
- **L55–57** Lapisan dasar CARTO **gelap tanpa label**.
- **L58–59** Membuat *pane* (lapisan) khusus `heat` di atas peta dasar untuk peta panas yang di-*blur*.
- **L60–62** Pane `labels` untuk nama kota CARTO, diletakkan **di atas** peta panas agar nama kota tetap terbaca. `pointerEvents: none` membuat label tidak menghalangi klik.
- **L63** Tombol zoom dipindah ke kanan bawah.
- **L65** `heatRenderer`: penggambar *canvas* di pane `heat`. Canvas jauh lebih ringan daripada ratusan elemen SVG.
- **L66–68** Tiga grup lapisan: `heatLayer` (warna yang di-*blur*), `hitLayer` (kotak transparan untuk hover/klik, karena lapisan yang di-*blur* tidak bisa diklik dengan tepat), dan `hotLayer` (titik api).
- **L71** Klik di mana saja pada peta → `selectLocation`.
- **L74–81** `updateHeatBlur`: menghitung lebar satu sel grid dalam piksel pada zoom sekarang, lalu mengatur blur ≈ 45% lebar sel (min 8, maks 70 px). Tanpa ini, saat di-*zoom in* sel kembali terlihat kotak-kotak. Dipanggil setiap selesai zoom.
- **L83–86** `cellBounds`: sudut kotak sel (pusat ± setengah langkah).
- **L88–108** `drawGrid`: menggambar peta risiko.
  - **L89** hapus gambar lama;
  - **L91** berhenti jika data belum ada atau sakelar "Peta panas" mati;
  - **L93–96** kotak berwarna di lapisan panas. Kepekatannya 0,35–0,85 sesuai `risk_index`, jadi makin berisiko makin pekat;
  - **L97** kotak transparan pasangannya di `hitLayer`;
  - **L98–99** saat kursor di atas sel, tampilkan garis putus-putus;
  - **L100–104** tooltip: level, indeks, suhu, kelembapan, angin, hujan 7 hari, dan jumlah titik panas;
  - **L105** klik sel → prediksi detail. `stopPropagation` mencegah klik peta ikut terpicu (supaya tidak dua kali).

#### HUD, hari, dan pemutaran (L110–176)
- **L110–122** `updateHud`: menghitung % sel yang Tinggi/Siaga, rata-rata indeks, dan level tertinggi, lalu menganimasikannya.
- **L124–127** `loadGrid(day)`: ambil peta hari itu. Jika sudah pernah diambil, pakai cache `grids` (tidak memanggil server lagi).
- **L129–143** `showDay(day)`: tampilkan peta untuk hari tertentu, yaitu memperbarui label tanggal, menandai tombol hari aktif, memuat data, menggambar peta, HUD, dan ringkasan, serta chip mode cuaca.
- **L145–151** `buildDays`: membuat 7 tombol hari (tanggal + nama hari). Klik tombol → hentikan pemutaran lalu tampilkan hari itu.
- **L154–160** `paintDayTicks`: garis kecil di bawah setiap tombol hari diwarnai sesuai level **tertinggi** hari itu, jadi sekilas terlihat hari mana yang paling berbahaya.
- **L162–165** `preloadAll`: mengambil ketujuh peta sekaligus secara paralel (`Promise.all`). Backend menyimpan cuaca di cache, jadi ini cepat.
- **L167–176** Tombol ▶: memuat semua hari, lalu setiap 1,3 detik maju ke hari berikutnya (berputar 0→6→0). Klik lagi untuk berhenti.

#### Titik panas (L178–208)
- **L178–201** `loadHotspots`: mengambil titik panas 48 jam. Jika ≤ 400 titik, setiap titik menjadi penanda animasi `.fire` dengan jeda animasi acak (`--d`) agar tidak berdenyut serentak. Jika lebih, dipakai `circleMarker` biasa. Setiap titik punya popup (tanggal, jam UTC, keyakinan, FRP, satelit). Statistik HUD dan teks di tab Ringkasan juga diperbarui.
- **L203–208** `setModeChip`: chip menjadi hijau "LIVE" atau kuning "DEMO".

#### Gauge (L211–255)
- **L211** Panjang busur setengah lingkaran berjari-jari 80 = π × 80.
- **L212–237** `gaugeSVG`: membuat gauge dalam SVG, yaitu gradasi hijau→merah, filter blur untuk efek cahaya, jalur abu-abu, 11 garis skala (dihitung dengan sin/cos), dua busur berwarna (satu di-*blur* untuk pendar, satu tajam), penunjuk berupa titik putih yang berputar di ujung busur, angka indeks, dan label.
- **L238–251** `setGauge(el, index)`: teknik **`stroke-dashoffset`**. Busur digambar sebagai garis putus-putus sepanjang busur itu sendiri, lalu digeser supaya hanya `index%` yang terlihat. Penunjuk diputar dari −90° (indeks 0) sampai +90° (indeks 100). Transisi CSS membuat gerakannya mulus, dan angka di tengah ikut beranimasi.
- **L252–255** `setRiskCard`: mengatur variabel warna `--c` kartu sesuai level, dan menambahkan efek alarm (`lvl3`) untuk Siaga Darurat.

#### Prediksi lokasi (L258–339)
- **L258** Ikon penanda bidik.
- **L260–276** `selectLocation(lat, lon, fly)`: pindah ke tab Lokasi, pasang atau pindahkan penanda, opsional terbang (`flyTo`) ke lokasi, tampilkan "Memindai…", lalu panggil `/api/predict`.
- **L278–314** `renderLocation(d)`: mengisi tab Lokasi.
  - **L280–281** koordinat dan peringatan jika di luar Kalimantan;
  - **L282–286** kartu, gauge, nama level, keyakinan;
  - **L286–287** bar probabilitas;
  - **L289–294** kartu 7 kondisi (ikon, label, nilai, satuan);
  - **L296–308** grafik batang 7 hari. Tinggi batang = `risk_index`. Batang mulai dari tinggi 0, lalu `void b.offsetHeight` memaksa browser "mencatat" tinggi 0 terlebih dahulu, sehingga perubahan ke tinggi sebenarnya menjadi animasi tumbuh. `transitionDelay` membuat batang tumbuh bergantian;
  - **L310** mencari hari terburuk dalam prakiraan;
  - **L311–313** kotak rekomendasi berwarna sesuai level.
- **L316–318** `growBars`: animasi bar probabilitas dengan teknik yang sama.
- **L320–325** `probaBars`: HTML 4 bar probabilitas.
- **L327–339** `advice`: teks rekomendasi tindakan per level (misalnya Siaga → kerahkan patroli, koordinasi BPBD, siapkan masker), ditambah info jumlah titik panas terdekat dan peringatan jika risiko diprakirakan naik.

#### Ringkasan (L342–373)
- **L342–356** `donutSVG`: diagram donat dari 4 lingkaran SVG. Setiap lingkaran hanya menampilkan sepotong keliling (`stroke-dasharray`) yang digeser (`stroke-dashoffset`) agar potongan-potongannya bersambung. Di tengahnya ditampilkan % wilayah ≥ Tinggi.
- **L358–373** `renderSummary`: donut, daftar jumlah per kelas, dan **8 sel paling berisiko** (diurutkan berdasarkan `risk_index`). Klik salah satunya → terbang ke lokasi dan tampilkan prediksi.

#### Simulasi (L376–426)
- **L376–384** `SIM_FIELDS`: definisi 7 slider (nama fitur, label, min, maks, langkah, satuan).
- **L385–389** `PRESETS`: tiga skenario siap pakai (musim hujan, kemarau, El Niño).
- **L391–399** `buildSim`: membuat slider. Setiap kali digeser, label diperbarui segera, tetapi prediksi baru dikirim 120 ms setelah geseran berhenti (*debounce*) agar server tidak dibanjiri permintaan.
- **L400–403** `setSim`: mengisi semua slider dari preset.
- **L404–411** `updateSimLabels`: menampilkan nilai dan mewarnai jalur slider sampai posisi kenop.
- **L412–426** `runSim`: mengirim 7 nilai ke `POST /api/predict/manual`, lalu menampilkan gauge, nama level, keyakinan, dan probabilitas.

#### Tab Model AI (L429–459)
- **L429–459** `renderModel`: mengambil `/api/model` lalu menampilkan 4 kartu metrik, bar feature importance (dinormalkan ke fitur terbesar), confusion matrix sebagai *heatmap* (diagonal benar = cyan, salah = merah, kepekatan sesuai jumlah), detail model, dan peringatan jika data latihnya sintetis.

#### Penghubung UI dan inisialisasi (L462–505)
- **L462–465** `moveInk`: memindahkan garis bawah tab ke posisi dan lebar tab aktif.
- **L466–470** `switchTab`: menandai tab aktif dan menampilkan isinya.
- **L471–477** Memasang *event*: klik tab, ubah ukuran jendela, tombol kota cepat, tombol pindai ulang, sakelar peta panas, sakelar titik panas.
- **L479–505** `init()`, fungsi yang langsung dijalankan saat halaman dibuka:
  - **L480–481** posisikan garis tab dan buat tombol hari;
  - **L483–490** ambil `/api/status`, isi chip model, gambar garis batas Kalimantan (dua lapis: garis tebal transparan untuk pendar + garis putus-putus tipis), lalu `fitBounds` agar Kalimantan pas di layar;
  - **L491–494** jika backend tidak bisa dihubungi, tampilkan pesan cara menjalankannya;
  - **L496–499** buat simulasi, isi tab model, tampilkan peta hari ini dan titik panas, lalu muat 6 hari lainnya di latar belakang;
  - **L501–504** *Deep link*: `?lat=..&lon=..` langsung membuka lokasi, `?tab=model` membuka tab, `?day=3` membuka hari tertentu. Berguna untuk presentasi atau berbagi tautan.

---

## 9. Referensi API

Dokumentasi interaktif otomatis tersedia di **http://127.0.0.1:8000/docs** saat server berjalan.

| Metode | Endpoint | Parameter | Keluaran |
|---|---|---|---|
| GET | `/api/status` | – | Ringkasan model, status sumber data, definisi kelas dan fitur, garis batas Kalimantan |
| GET | `/api/model` | – | Seluruh isi `metrics.json` |
| GET | `/api/hotspots` | `days` (1–5, bawaan 2) | Daftar titik panas + mode live/demo |
| GET | `/api/predict` | `lat`, `lon` | Risiko hari ini + prakiraan 7 hari untuk satu lokasi |
| GET | `/api/risk-grid` | `day` (0–6, bawaan 0) | Risiko semua sel grid Kalimantan + ringkasan |
| POST | `/api/predict/manual` | JSON 7 fitur | Prediksi dari nilai yang diberikan |

Contoh permintaan simulasi:

```bash
curl -X POST http://127.0.0.1:8000/api/predict/manual \
  -H "Content-Type: application/json" \
  -d '{"temp_max":35.5,"rh_min":42,"precip":0,"wind_max":24,"precip_7d":1,"dry_days":28,"hotspots_25km":18}'
```

Contoh jawaban:

```json
{
  "features": {"temp_max": 35.5, "rh_min": 42.0, "precip": 0.0, "wind_max": 24.0,
               "precip_7d": 1.0, "dry_days": 28, "hotspots_25km": 18},
  "level": 3, "name": "Siaga Darurat", "name_en": "Emergency", "color": "#ff2d55",
  "confidence": 1.0,
  "probabilities": {"Rendah": 0.0, "Sedang": 0.0, "Tinggi": 0.0, "Siaga Darurat": 1.0},
  "risk_index": 100.0
}
```

---

## 10. Keterbatasan dan Catatan untuk Naskah PKM

1. **Model bawaan dilatih dengan data sintetis.** Akurasi 89,9% hanya menunjukkan bahwa Random Forest mampu mempelajari pola yang kita buat sendiri. Untuk naskah, jalankan `build_real_dataset` dan `train_model --split time`, lalu laporkan angka dari data asli. Kemungkinan besar angkanya **lebih rendah** daripada 90%, dan itu wajar untuk prediksi kebakaran nyata.
2. **Kalimat di naskah yang perlu disesuaikan:**
   - Metode no. 2 menyebut "normalisasi skala variabel", padahal normalisasi tidak dilakukan (lihat 5.5 untuk kalimat penggantinya).
   - Metode no. 1 sebaiknya menyebut fitur turunan `precip_7d` dan `dry_days`.
   - Metode no. 3: tambahkan cara pelabelan (titik panas 3 hari ke depan) dan jenis split (berdasarkan waktu).
   - Hasil: "curah hujan dan kelembapan paling dominan" harus dicek ulang dengan feature importance dari model data asli.
   - Hasil: laporkan F1 makro dan recall kelas Tinggi/Siaga, tidak hanya akurasi.
3. **Titik panas masa depan tidak diketahui.** Untuk prakiraan H+1 s.d. H+6, jumlah titik panas diasumsikan sama dengan hari ini.
4. **Label berbasis titik panas FIRMS** bisa melewatkan api di bawah awan atau asap dan bisa memuat titik panas non-kebakaran.
5. **Belum memakai data spasial statis** seperti peta sebaran dan kedalaman gambut, tutupan lahan, atau jarak ke kanal dan jalan. Data ini kemungkinan besar akan meningkatkan akurasi dan cocok sebagai penelitian lanjutan.
6. **Resolusi grid 0,6° (±67 km)** cocok untuk gambaran regional, belum untuk tingkat desa. Bisa diperkecil dengan `GRID_STEP` di `.env`, dengan konsekuensi lebih banyak panggilan API.
7. **Hyperparameter belum dioptimasi otomatis** (lihat 5.7).

---

## 11. Pertanyaan yang Mungkin Diajukan Juri

**"Kenapa Random Forest, bukan deep learning?"**
Data kita berbentuk tabel dengan 7 fitur. Untuk data seperti ini, model berbasis pohon umumnya setara atau lebih baik daripada neural network, butuh data jauh lebih sedikit, tidak memerlukan GPU, dan bisa dijelaskan lewat feature importance. Ini sejalan dengan tujuan transparansi di naskah.

**"Bagaimana Anda tahu modelnya tidak overfitting?"**
Model dievaluasi dengan 20% data yang tidak pernah dilihat saat training. Kedalaman pohon dibatasi (`max_depth=14`), setiap daun minimal berisi 4 contoh, dan hasilnya adalah rata-rata 200 pohon. Untuk data asli, kami memakai split berdasarkan waktu agar tidak ada kebocoran data dari hari-hari yang berdekatan.

**"Akurasi 90% itu dari data apa?"**
*(Jawab jujur.)* Dari data sintetis yang meniru iklim Kalimantan, untuk membuktikan bahwa alur sistemnya berjalan. Hasil dengan data asli NASA FIRMS dan Open-Meteo 2019–2023 adalah … *(isi setelah training data asli)*.

**"Kenapa labelnya dari titik panas 3 hari ke depan?"**
Karena tujuannya peringatan dini. Model harus memberi tahu **sebelum** api muncul. Kalau labelnya dari hari yang sama, model hanya menyalin apa yang sudah dilihat satelit.

**"Kenapa tidak pakai sensor IoT?"**
Sensor fisik mahal, jangkauannya kecil, dan sulit dirawat di hutan gambut terpencil. Data satelit dan API cuaca mencakup seluruh Kalimantan, gratis, dan diperbarui setiap hari.

**"Kalau internet atau API mati, bagaimana?"**
Aplikasi tetap berjalan dalam mode demo, dan label di dashboard berubah menjadi DEMO sehingga pengguna tidak tertipu. Data cuaca juga disimpan di cache selama 1 jam.

**"Apa beda indeks risiko dan level?"**
Level adalah kelas dengan probabilitas tertinggi. Indeks (0–100) adalah rata-rata kelas yang dibobot dengan probabilitasnya, sehingga bisa membedakan "Tinggi hampir Siaga" (indeks ±80) dari "Tinggi hampir Sedang" (indeks ±55).
