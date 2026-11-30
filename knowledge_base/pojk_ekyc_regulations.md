# POJK, UU PDP & Klausul Pasal Resmi Kepatuhan e-KYC Perbankan Indonesia

## 1. Dasar Hukum & Klausul Pasal Resmi Verifikasi Elektronik (POJK No. 8 Tahun 2023 & Histori POJK 12/2017 - 23/2019)
Implementasi sistem *Electronic Know Your Customer* (e-KYC) pada sektor perbankan Indonesia tunduk pada klausul peraturan perundang-undangan berikut:
- **POJK No. 8 Tahun 2023 (APU-PPT & PPSPM — Menggantikan POJK 12/2017 jo. POJK 23/2019)**:
  - **POJK No. 8 Tahun 2023 Pasal 21 ayat (1) & ayat (2)**: Penyedia Jasa Keuangan (PJK) wajib melakukan identifikasi data pendukung serta verifikasi kebenaran dan kesesuaian profil Calon Nasabah melalui tiga mekanisme: tatap muka langsung (**ayat (2) huruf a**), tatap muka secara elektronik (**ayat (2) huruf b**), dan/atau **tidak tatap muka secara elektronik / e-KYC** (**ayat (2) huruf c**).
  - **POJK No. 8 Tahun 2023 Pasal 21 ayat (4), (5), & (6) (Standar 2 Faktor Keaslian)**: Dalam verifikasi tidak tatap muka secara elektronik (**Pasal 21 ayat (5)**), PJK wajib memanfaatkan data kependudukan (Dukcapil) serta menerapkan paling sedikit **2 (dua) faktor keaslian (*authentication factors*)**: *(1) something you are* berupa karakteristik fisik/biometrik wajah (*facial recognition*), dan *(2) something you have* berupa dokumen identitas resmi (e-KTP) disertai pendukung seperti OTP atau tanda tangan digital (serta opsional *something you know* pada **ayat (6)**).
  - **POJK No. 8 Tahun 2023 Pasal 22 ayat (1)-(4)**: Jika memanfaatkan perangkat lunak/keras pihak ketiga dalam verifikasi elektronik, PJK wajib memiliki perjanjian kerja sama tertulis dengan pihak ketiga berbadan hukum yang memenuhi syarat keamanan data serta akses kependudukan.
  - **POJK No. 8 Tahun 2023 Pasal 63 ayat (1)**: PJK wajib menatausahakan dokumen yang terkait dengan data Calon Nasabah dan hasil transaksi selama paling singkat **5 (lima) tahun** sejak berakhirnya hubungan usaha atau ditemukannya ketidaksesuaian transaksi.
- **Kerangka Historis Transisi — POJK No. 12/POJK.01/2017 jo. POJK No. 23/POJK.01/2019 Pasal 17**:
  - **Pasal 17 ayat (2) & ayat (3)**: Pertemuan langsung (*face-to-face*) dalam verifikasi Calon Nasabah dapat digantikan dengan verifikasi melalui sarana elektronik milik PJK atau milik pihak ketiga.
  - **Pasal 17 ayat (3a) & ayat (3b)**: Pihak ketiga penyedia sarana verifikasi elektronik wajib memperoleh persetujuan OJK dan memenuhi tata cara kerja sama yang ditetapkan OJK.

## 2. Pelindungan Data Biometrik & Zero Data Retention (UU No. 27 Tahun 2022 - UU PDP)
Pemrosesan citra e-KTP, NIK, dan embedding wajah wajib mematuhi ketentuan **Undang-Undang No. 27 Tahun 2022 tentang Pelindungan Data Pribadi (UU PDP)**:
- **UU No. 27 Tahun 2022 Pasal 4 ayat (1) & ayat (2) huruf b**: Mengkategorikan **data biometrik** sebagai **Data Pribadi yang bersifat spesifik** karena memungkinkan identifikasi unik individu dan berisiko tinggi bila disalahgunakan, sehingga mewajibkan pengamanan ekstra ketat.
- **UU No. 27 Tahun 2022 Pasal 35 & Pasal 39**: Mewajibkan Pengendali Data Pribadi (**Pasal 35**) dan Prosesor Data Pribadi (**Pasal 39**) untuk melindungi dan memastikan keamanan Data Pribadi dari pemrosesan maupun akses secara tidak sah (diterapkan di sistem via inferensi biometrik lokal CUDA tanpa upload ke cloud eksternal dan isolasi PII dari Cloud LLM).
- **UU No. 27 Tahun 2022 Pasal 8, Pasal 43, & Pasal 44**: Menjamin hak subjek data untuk penghapusan (**Pasal 8**), mewajibkan penghapusan data yang tidak lagi diperlukan untuk tujuan pemrosesan (**Pasal 43**), serta pemusnahan data setelah habis masa retensi (**Pasal 44**) — diimplementasikan melalui penghapusan berkas unggahan sementara (*zero temporary file retention*) serta masking 6-digit tengah NIK (`317101******0001`) dan `nik_sha256` pada webhook HMAC-SHA256.

## 3. Audit Trail TI & Ketahanan Siber (POJK No. 11/POJK.03/2022 & SEOJK No. 29/SEOJK.03/2022)
- **POJK No. 11/POJK.03/2022 Pasal 54 ayat (2)**: Bank wajib memastikan ketersediaan **jejak audit (*audit trail*)** atas seluruh kegiatan penyelenggaraan teknologi informasi untuk keperluan pengawasan, penegakan hukum, penyelesaian sengketa, verifikasi, pengujian, dan pemeriksaan regulator.
- **SEOJK No. 29/SEOJK.03/2022 (Ketahanan & Keamanan Siber Bank Umum)**: Mewajibkan pengelolaan, cadangan (*back-up*), dan proteksi *audit log*, *system log*, dan *configuration log* secara terpusat terhadap modifikasi tidak sah serta mekanisme deteksi dini atas anomali dan akses ilegal (diimplementasikan melalui tabel MySQL `audit_records`, `webhook_logs`, failover SQLite, serta penandatanganan webhook `HMAC-SHA256`).

## 4. Standar Ambang Batas Biometrik Wajah & Validasi Wilayah Kemendagri (Implementasi Pasal 21 ayat (5) POJK 8/2023)
Untuk memenuhi pilar **kepemilikan dokumen (`something you have`)** dan **ciri biologis unik (`something you are`)**:
- **Validasi Identitas & Kemendagri Nasional**: 16-digit NIK dibedah secara matematis (tanggal lahir & offset `+40` gender wanita) dan diverifikasi silang terhadap dataset penuh **38 Provinsi, 514 Kabupaten/Kota, dan 7.285 Kecamatan** Kemendagri.
- **Model Biometrik**: FaceNet (`InceptionResnetV1` pretrained VGGFace2) menghasilkan vektor 512-D L2-normalized embedding secara lokal pada GPU CUDA.
- **Jarak Euclidean (L2 Distance)**: Ambang batas kelulusan perbankan adalah `L2 Distance <= 0.85` (zona review manual `L2 > 0.62`, dan jika `L2 > 0.85` wajib `REJECTED - Biometric Fraud`).
- **Cosine Similarity**: Nilai ambang batas minimal kelulusan adalah `Cosine Similarity >= 0.60` (`>= 60.0%`).

## 5. Standar Anti-Spoofing & Active Liveness (MediaPipe 478-Landmark EAR/MAR)
Untuk mencegah *Presentation Attack* (layar HP, foto cetak, video replay, kloning frame):
- **Passive Liveness**: Menguji varians Laplacian (`Laplacian Variance >= 30.0`, di bawah `25.0` terindikasi spoof layar/cetak) dan distribusi krominansi kulit `YCrCb`.
- **Active Liveness Backend 3-Tahap**: Anti-kloning antar-frame (`MAE < 1.2` ditolak sebagai `STATIC_FRAME_CLONE`) dan verifikasi geometris **MediaPipe `FaceLandmarker` 478-landmark** (Eye Aspect Ratio `EAR` + `eyeBlinkLeft/Right` untuk tahap kedipan dan Mouth Aspect Ratio `MAR` + `jawOpen` untuk tahap buka mulut):
  1. Wajah netral lurus terkalibrasi.
  2. Kedipan mata alami terukur EAR & blendshapes (*Blink Challenge*).
  3. Pembukaan rongga mulut terukur MAR & blendshapes (*Mouth Challenge*).

## 6. Standar Integritas Forensik Citra (Error Level Analysis - ELA)
Untuk mendeteksi manipulasi teks atau pasfoto KTP (Photoshop / GIMP / Canva):
- Citra KTP diuji dengan kompresi residual JPEG 90% (`Error Level Analysis`).
- Ambang batas forensik: dokumen asli homogen memiliki `std <= 12.0`. Jika terdeteksi `std > 12.0` dan `max > 220`, sistem otomatis menetapkan status `REJECTED (Tampered Document)`.
