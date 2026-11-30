"""
Generator Buku Panduan Resmi Lengkap (Comprehensive Master PDF Manual):
Buku Pedoman Standar Operasional e-KYC, Biometrik Wajah, Anti-Fraud, & Regulasi OJK 2026.
Menghasilkan dokumen multi-halaman berstandar enterprise untuk RAG Knowledge Base.
"""

import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, HRFlowable, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfgen import canvas

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_DIR = os.path.join(BASE_DIR, "knowledge_base")
os.makedirs(KNOWLEDGE_DIR, exist_ok=True)

pdf_path = os.path.join(KNOWLEDGE_DIR, "BUKU_PANDUAN_AUDIT_EKYC_DAN_REGULASI_OJK_2026.pdf")


class NumberedCanvas(canvas.Canvas):
    """Canvas kustom untuk menambahkan Header & Footer resmi beserta nomor halaman otomatis."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica-Bold", 7.5)
        self.setFillColor(colors.HexColor("#64748b"))

        # Header (Halaman 2 ke atas)
        if self._pageNumber > 1:
            self.drawString(40, 760, "PEDOMAN TEKNIS e-KYC & KEPATUHAN BIOMETRIK PERBANKAN NASIONAL | DOKUMEN RESMI OJK-BND-2026")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(40, 754, 572, 754)

        # Footer (Semua halaman)
        self.setStrokeColor(colors.HexColor("#cbd5e1"))
        self.setLineWidth(0.5)
        self.line(40, 42, 572, 42)

        self.setFont("Helvetica", 7.5)
        self.drawString(40, 30, "Bank Nusantara Digital Tbk. & Direktorat Kepatuhan OJK RI - Dokumen Rahasia Perbankan (Level-1)")
        page_str = f"Halaman {self._pageNumber} dari {page_count}"
        self.drawRightString(572, 30, page_str)

        self.restoreState()


doc = SimpleDocTemplate(
    pdf_path,
    pagesize=letter,
    leftMargin=40,
    rightMargin=40,
    topMargin=48,
    bottomMargin=52
)

styles = getSampleStyleSheet()

# Gaya Teks Enterprise
cover_badge = ParagraphStyle(
    'CoverBadge',
    parent=styles['Normal'],
    fontName='Helvetica-Bold',
    fontSize=8.5,
    leading=11,
    textColor=colors.HexColor('#1d4ed8'),
    alignment=1,
    spaceAfter=6
)

cover_title = ParagraphStyle(
    'CoverTitle',
    parent=styles['Heading1'],
    fontName='Helvetica-Bold',
    fontSize=18,
    leading=22,
    textColor=colors.HexColor('#0f172a'),
    alignment=1,
    spaceAfter=6
)

cover_subtitle = ParagraphStyle(
    'CoverSubtitle',
    parent=styles['Normal'],
    fontName='Helvetica',
    fontSize=10,
    leading=14,
    textColor=colors.HexColor('#475569'),
    alignment=1,
    spaceAfter=14
)

h1_style = ParagraphStyle(
    'Heading1_Custom',
    parent=styles['Heading2'],
    fontName='Helvetica-Bold',
    fontSize=12,
    leading=16,
    textColor=colors.HexColor('#1e3a8a'),
    spaceBefore=14,
    spaceAfter=5
)

h2_style = ParagraphStyle(
    'Heading2_Custom',
    parent=styles['Heading3'],
    fontName='Helvetica-Bold',
    fontSize=9.5,
    leading=13,
    textColor=colors.HexColor('#0369a1'),
    spaceBefore=8,
    spaceAfter=3
)

body_style = ParagraphStyle(
    'Body_Custom',
    parent=styles['Normal'],
    fontName='Helvetica',
    fontSize=8.2,
    leading=12,
    textColor=colors.HexColor('#1e293b'),
    spaceAfter=4
)

bullet_style = ParagraphStyle(
    'Bullet_Custom',
    parent=styles['Normal'],
    fontName='Helvetica',
    fontSize=8.2,
    leading=11.5,
    textColor=colors.HexColor('#334155'),
    leftIndent=12,
    spaceAfter=2.5
)

callout_box = ParagraphStyle(
    'Callout_Custom',
    parent=styles['Normal'],
    fontName='Helvetica-Oblique',
    fontSize=8,
    leading=11.5,
    textColor=colors.HexColor('#0c4a6e')
)

story = []

# ===========================================================================
# COVER / HEADER RESMI
# ===========================================================================
story.append(Paragraph('DIREKTORAT PENGAWASAN TEKNOLOGI INFORMASI DAN KEPATUHAN AUDIT', cover_badge))
story.append(Paragraph('BUKU PANDUAN RESMI AUDIT KEPATUHAN e-KYC, BIOMETRIK WAJAH, DAN ANTI-FRAUD PERBANKAN NASIONAL', cover_title))
story.append(Paragraph('Standar Operasional Prosedur Verifikasi Digital, Forensik Citra ELA, dan Otomasi Webhook | Edisi Master 2026', cover_subtitle))
story.append(HRFlowable(width='100%', thickness=2, color=colors.HexColor('#2563eb'), spaceAfter=12))

# Metadata Table
meta_data = [
    [Paragraph('<b>Nomor Registrasi Regulasi:</b> OJK-BND-SOP-2026-MASTER-V4', body_style), Paragraph('<b>Status Regulasi:</b> WAJIB DIPATUHI (Mandatory Compliance)', body_style)],
    [Paragraph('<b>Klasifikasi Keamanan:</b> SANGAT RAHASIA / PERBANKAN KELAS-1', body_style), Paragraph('<b>Periode Berlaku:</b> Tahun Anggaran 2026 - 2029', body_style)],
    [Paragraph('<b>Pilar Pengawasan:</b> Ditjen Dukcapil RI, OJK, dan Bank Indonesia', body_style), Paragraph('<b>Teknologi Inti:</b> FaceNet VGGFace2, EasyOCR CUDA, JPEG ELA', body_style)]
]
t_meta = Table(meta_data, colWidths=[260, 260])
t_meta.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f8fafc')),
    ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#cbd5e1')),
    ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#e2e8f0')),
    ('TOPPADDING', (0,0), (-1,-1), 4),
    ('BOTTOMPADDING', (0,0), (-1,-1), 4),
]))
story.append(t_meta)
story.append(Spacer(1, 10))

# ===========================================================================
# BAB 1: KERANGKA HUKUM & REGULASI NASIONAL
# ===========================================================================
story.append(Paragraph('BAB I: LANDASAN YURIDIS &amp; KLAUSUL PASAL RESMI REGULASI OJK / UU PDP', h1_style))
story.append(Paragraph('Setiap penyelenggara layanan perbankan dan fintech di Indonesia yang menerapkan Customer Due Diligence (CDD) serta verifikasi nasabah secara tidak tatap muka elektronik (e-KYC) wajib mematuhi klausul pasal resmi berikut:', body_style))
story.append(Paragraph('&bull; <b>POJK Nomor 8 Tahun 2023 Pasal 21 ayat (1) &amp; ayat (2) (Menggantikan POJK No. 12/POJK.01/2017 jo. POJK No. 23/POJK.01/2019 Pasal 17 ayat (2)-(3b)):</b> PJK wajib melakukan identifikasi dan verifikasi kebenaran data serta kesesuaian profil Calon Nasabah, yang menurut <b>Pasal 21 ayat (2) huruf c</b> dapat dilakukan secara <b>tidak tatap muka secara elektronik (e-KYC)</b> (sebelumnya diatur pada Pasal 17 ayat (3) POJK 23/2019).', bullet_style))
story.append(Paragraph('&bull; <b>POJK Nomor 8 Tahun 2023 Pasal 21 ayat (4), (5) &amp; (6) — Wajib 2 Faktor Keaslian:</b> Pada mekanisme tidak tatap muka elektronik, <b>Pasal 21 ayat (5)</b> mewajibkan pemanfaatan data kependudukan (Dukcapil) serta paling sedikit 2 faktor keaslian: <i>something you are</i> (biometrik wajah/sidik jari/retina) dan <i>something you have</i> (dokumen KTP beserta OTP/tanda tangan digital). Penggunaan perangkat/layanan pihak ketiga diatur ketat di <b>Pasal 22 ayat (1)-(4)</b>.', bullet_style))
story.append(Paragraph('&bull; <b>POJK Nomor 8 Tahun 2023 Pasal 63 ayat (1) — Retensi Dokumen 5 Tahun:</b> PJK wajib menatausahakan seluruh dokumen profil Calon Nasabah/Nasabah dan hasil transaksi paling singkat <b>5 (lima) tahun</b> sejak berakhirnya hubungan usaha atau ditemukannya transaksi tidak wajar.', bullet_style))
story.append(Paragraph('&bull; <b>POJK Nomor 11/POJK.03/2022 Pasal 54 ayat (2) &amp; SEOJK Nomor 29/SEOJK.03/2022 (Audit Trail &amp; Keamanan Siber):</b> Bank wajib memastikan ketersediaan <b>jejak audit (audit trail)</b> atas seluruh kegiatan penyelenggaraan TI untuk pengawasan, verifikasi, dan penyelesaian sengketa, serta menjaga log audit tersentralisasi dan aman dari modifikasi tidak sah.', bullet_style))
story.append(Paragraph('&bull; <b>Undang-Undang No. 27 Tahun 2022 (UU PDP) Pasal 4 ayat (2) huruf b, Pasal 8, Pasal 35, Pasal 39, Pasal 43 &amp; Pasal 44:</b> <b>Pasal 4 ayat (2) huruf b</b> mengklasifikasikan <b>data biometrik</b> sebagai Data Pribadi Spesifik. <b>Pasal 35 &amp; 39</b> mewajibkan Pengendali/Prosesor mengamankan data dari akses ilegal; <b>Pasal 8, 43 &amp; 44</b> mengatur hak &amp; kewajiban penghapusan/pemusnahan data sementara setelah pemrosesan selesai serta penyensoran 6-digit tengah NIK (<code>317101******0001</code>).', bullet_style))
story.append(Paragraph('&bull; <b>Standar Keamanan Internasional:</b> Mengacu pada ISO/IEC 27001 (Sistem Manajemen Keamanan Informasi) dan ISO/IEC 30107 (Biometric Presentation Attack Detection).', bullet_style))

# ===========================================================================
# BAB 2: ARSITEKTUR PRE-PROCESSING & OCR LOKAL
# ===========================================================================
story.append(Paragraph('BAB II: ARSITEKTUR COMPUTER VISION &amp; OCR KTP LOKAL', h1_style))
story.append(Paragraph('Guna menjaga kedaulatan data perbankan tanpa kebocoran ke pihak ketiga (cloud-free processing), seluruh pipeline Computer Vision dijalankan 100% pada infrastruktur server lokal:', body_style))
story.append(Paragraph('&bull; <b>Auto-Deskewing &amp; 4-Point Perspective Warp:</b> Kartu KTP yang diunggah dalam kondisi miring di atas meja dideteksi sudut konturnya menggunakan algoritma kontur OpenCV, kemudian diluruskan secara otomatis menjadi persegi panjang tegak 90 derajat beresolusi standar ID-1 (1280x808 piksel).', bullet_style))
story.append(Paragraph('&bull; <b>Mesin OCR Lokal Terakselerasi GPU (EasyOCR + PyTorch CUDA):</b> Mengekstrak teks dokumen fisik dengan pra-pemrosesan kontras adaptif (CLAHE &amp; Otsu Thresholding), menghasilkan ekstraksi cepat sub-detik.', bullet_style))
story.append(Paragraph('&bull; <b>Validasi Kamus Wilayah Nasional Kemendagri Ditjen Dukcapil:</b> Sistem mencocokkan 6-digit awal NIK terhadap basis data penuh <b>38 Provinsi, 514 Kabupaten/Kota, dan 7.285 Kecamatan</b> resmi. Jika terdapat ketidakcocokan antara wilayah terdaftar NIK dengan alamat tertulis KTP, sistem memicu peringatan <i>Geographic Anomaly Spoofing</i>.', bullet_style))
story.append(Paragraph('&bull; <b>Ekstraksi 10 Elemen Kependudukan Wajib:</b> (1) NIK 16-Digit, (2) Nama Lengkap, (3) Tempat &amp; Tanggal Lahir, (4) Jenis Kelamin, (5) Golongan Darah, (6) Alamat Lengkap &amp; RT/RW, (7) Kelurahan/Desa &amp; Kecamatan, (8) Agama, (9) Status Perkawinan, dan (10) Pekerjaan &amp; Kewarganegaraan.', bullet_style))

story.append(PageBreak())

# ===========================================================================
# BAB 3: AMBANG BATAS BIOMETRIK WAJAH (FACENET VGGFACE2)
# ===========================================================================
story.append(Paragraph('BAB III: STANDAR BIOMETRIK WAJAH &amp; AMBANG BATAS AMAN (FACENET)', h1_style))
story.append(Paragraph('Sistem menerapkan verifikasi biometrik 2-Faktor berbasis deep neural network Inception-ResNet-V1 terlatih pada dataset VGGFace2 yang memetakan fitur wajah ke ruang vektor 512-dimensi L2-normalized:', body_style))
story.append(Paragraph('<b>Formula Jarak Euclidean (L2 Distance):</b> <code>L2 = &radic;&Sigma;(u_i - v_i)&sup2;</code>. Jarak mendekati 0.0 menandakan identitas kembar identik, sedangkan jarak di atas 0.85 menandakan dua individu yang berbeda secara genetik/struktural.', body_style))

bio_table_full = [
    [Paragraph('<b>Parameter Pengukuran</b>', body_style), Paragraph('<b>Ambang Batas (Threshold)</b>', body_style), Paragraph('<b>Kategori Akun Bank</b>', body_style), Paragraph('<b>Keputusan Audit</b>', body_style)],
    [Paragraph('L2 Euclidean Distance', body_style), Paragraph('<b>L2 &le; 0.70</b> (Sangat Identik)', body_style), Paragraph('Rekening Prioritas / Kredit', body_style), Paragraph('<font color="#047857"><b>APPROVED (High Confidence)</b></font>', body_style)],
    [Paragraph('L2 Euclidean Distance', body_style), Paragraph('<b>0.70 &lt; L2 &le; 0.85</b> (Standar)', body_style), Paragraph('Rekening Tabungan Reguler', body_style), Paragraph('<font color="#047857"><b>APPROVED (Standard)</b></font>', body_style)],
    [Paragraph('L2 Euclidean Distance', body_style), Paragraph('<b>L2 &gt; 0.85</b> (Tidak Cocok)', body_style), Paragraph('Semua Produk Perbankan', body_style), Paragraph('<font color="#b91c1c"><b>REJECTED (Biometric Fraud)</b></font>', body_style)],
    [Paragraph('Cosine Similarity', body_style), Paragraph('<b>Similarity &ge; 0.60</b> (60.0%)', body_style), Paragraph('Batas Minimal Kesamaan', body_style), Paragraph('Toleransi perubahan usia/kacamata', body_style)],
    [Paragraph('False Acceptance Rate (FAR)', body_style), Paragraph('<b>FAR &le; 0.001%</b> (1 : 100.000)', body_style), Paragraph('Kepatuhan Audit OJK', body_style), Paragraph('Standar baku industri perbankan', body_style)],
    [Paragraph('False Rejection Rate (FRR)', body_style), Paragraph('<b>FRR &le; 1.2%</b>', body_style), Paragraph('Kenyamanan Nasabah Awam', body_style), Paragraph('Meminimalisir penolakan salah nasabah asli', body_style)]
]
t_bio_full = Table(bio_table_full, colWidths=[130, 130, 120, 140])
t_bio_full.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e0f2fe')),
    ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#93c5fd')),
    ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#bfdbfe')),
    ('TOPPADDING', (0,0), (-1,-1), 3.5),
    ('BOTTOMPADDING', (0,0), (-1,-1), 3.5),
]))
story.append(t_bio_full)
story.append(Spacer(1, 8))

# ===========================================================================
# BAB 4: STANDAR TEKNIS ANTI-SPOOFING & ACTIVE LIVENESS
# ===========================================================================
story.append(Paragraph('BAB IV: PERTAHANAN GANDA ANTI-SPOOFING &amp; ACTIVE LIVENESS (ISO 30107)', h1_style))
story.append(Paragraph('Untuk mengantisipasi ancaman Presentation Attack (menggunakan foto kertas cetak, layar HP resolusi tinggi, rekaman video medsos, atau topeng silikon 3D), sistem mewajibkan pertahanan dua lapis:', body_style))
story.append(Paragraph('<b>1. Passive Texture &amp; Frequency Domain Analysis:</b>', h2_style))
story.append(Paragraph('&bull; <i>Laplacian Pores Variance:</i> Menghitung varians ketajaman mikrotekstur pori kulit 3D. Nilai <code>Laplacian &ge; 30.0</code> wajib terpenuhi. Nilai di bawah 25.0 menandakan tekstur layar datar LCD/OLED yang buram atau pantulan kertas cetak.', bullet_style))
story.append(Paragraph('&bull; <i>Distribusi Krominansi YCbCr:</i> Menganalisis spektrum warna kulit alami terhadap pendaran cahaya biru (blue light spectrum) dari layar perangkat digital.', bullet_style))
story.append(Paragraph('<b>2. Active Interactive Challenge (State Machine 3-Tahap + MediaPipe 478-Landmark EAR/MAR):</b>', h2_style))
story.append(Paragraph('&bull; <i>Tahap 1 (Kalibrasi Posisi Netral &amp; Anti-Clone):</i> Wajah wajib berada di posisi netral; backend memvalidasi selisih piksel antar-frame (menolak <code>STATIC_FRAME_CLONE</code> bila MAE &lt; 1.2).', bullet_style))
story.append(Paragraph('&bull; <i>Tahap 2 (Tantangan Berkedip / Blink Challenge):</i> Pengguna diminta berkedip secara alami. Backend mengukur <b>Eye Aspect Ratio (EAR)</b> dan blendshapes <code>eyeBlinkLeft/Right</code> lewat 478 landmark wajah MediaPipe FaceLandmarker.', bullet_style))
story.append(Paragraph('&bull; <i>Tahap 3 (Tantangan Buka Mulut / Mouth Open):</i> Pengguna membuka mulut; backend memverifikasi <b>Mouth Aspect Ratio (MAR)</b> dan blendshape <code>jawOpen</code> untuk membuktikan kehadiran fisik real-time.', bullet_style))
story.append(Paragraph('&bull; <i>Tahap 4 (Optical Flash Capture):</i> Kilat putih layar otomatis menerangi wajah saat jepretan final diambil, menciptakan refleksi kornea mata manusia asli (corneal specular reflection) yang mustahil dipalsukan oleh kertas foto.', bullet_style))

story.append(PageBreak())

# ===========================================================================
# BAB 5: FORENSIK DIGITAL ERROR LEVEL ANALYSIS (ELA)
# ===========================================================================
story.append(Paragraph('BAB V: FORENSIK MANIPULASI CITRA (ERROR LEVEL ANALYSIS - ELA)', h1_style))
story.append(Paragraph('Error Level Analysis (ELA) adalah teknik forensik digital untuk mengidentifikasi area gambar yang telah dimodifikasi atau ditempel menggunakan perangkat lunak grafis seperti Adobe Photoshop, GIMP, atau Canva:', body_style))
story.append(Paragraph('&bull; <b>Prinsip Kompresi Residual JPEG:</b> Setiap berkas JPEG yang disimpan berulang kali mengalami degradasi kualitas yang dapat diprediksi pada matriks Discrete Cosine Transform (DCT). Bila suatu KTP asli diedit sebagian (misalnya mengganti angka NIK atau foto), area editan baru memiliki laju kesalahan kuantisasi kompresi yang berbeda drastis dibandingkan latar belakang kartu asli.', bullet_style))
story.append(Paragraph('&bull; <b>Metodologi Pengujian:</b> Citra KTP disimpan ulang pada rasio kompresi 90%. Sistem menghitung selisih mutlak piksel <code>|Orig - Resaved| &times; 15.0</code> dan mengevaluasi deviasi standar serta nilai puncak residual.', bullet_style))

ela_table = [
    [Paragraph('<b>Indikator Forensik ELA</b>', body_style), Paragraph('<b>Rentang Nilai</b>', body_style), Paragraph('<b>Status Dokumen</b>', body_style), Paragraph('<b>Tindakan Kepatuhan</b>', body_style)],
    [Paragraph('Deviasi Standar Residual (std)', body_style), Paragraph('<b>std &le; 12.0</b>', body_style), Paragraph('<font color="#047857"><b>Dokumen Asli Homogen</b></font>', body_style), Paragraph('Proses e-KYC dapat dilanjutkan', body_style)],
    [Paragraph('Deviasi Standar Residual (std)', body_style), Paragraph('<b>std &gt; 12.0</b>', body_style), Paragraph('<font color="#b91c1c"><b>Diduga Manipulasi Digital</b></font>', body_style), Paragraph('Vonis REJECTED (Tampered Document)', body_style)],
    [Paragraph('Nilai Puncak Piksel (max)', body_style), Paragraph('<b>max &gt; 220</b>', body_style), Paragraph('<font color="#b91c1c"><b>Splicing Font Terdeteksi</b></font>', body_style), Paragraph('Blokir pembukaan rekening seketika', body_style)]
]
t_ela = Table(ela_table, colWidths=[140, 100, 140, 140])
t_ela.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#fef3c7')),
    ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#fde68a')),
    ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#fef08a')),
    ('TOPPADDING', (0,0), (-1,-1), 3.5),
    ('BOTTOMPADDING', (0,0), (-1,-1), 3.5),
]))
story.append(t_ela)
story.append(Spacer(1, 8))

# ===========================================================================
# BAB 6: DATABASE AUDIT TRAIL & REKAP LAPORAN CSV
# ===========================================================================
story.append(Paragraph('BAB VI: TATA KELOLA DATABASE AUDIT &amp; SERTIFIKASI FORENSIK RESMI', h1_style))
story.append(Paragraph('Seluruh aktivitas verifikasi dicatat secara permanen untuk memenuhi ketentuan retensi dokumen paling singkat 5 tahun (<b>POJK No. 8 Tahun 2023 Pasal 63 ayat (1)</b>) dan ketersediaan jejak audit TI (<b>POJK No. 11/POJK.03/2022 Pasal 54 ayat (2) &amp; SEOJK No. 29/SEOJK.03/2022</b>):', body_style))
story.append(Paragraph('&bull; <b>Penyimpanan MySQL Enterprise (ekyc_bank_db):</b> Setiap transaksi tersimpan di tabel <code>audit_records</code> mencakup Nomor Referensi Unik (UUID), NIK tersensor, skor biometrik, skor liveness, skor integritas ELA, dan 10 kolom KTP lengkap.', bullet_style))
story.append(Paragraph('&bull; <b>Arsitektur Failover Otomatis:</b> Jika database MySQL mengalami gangguan koneksi, sistem secara transparan mengalihkan operasi ke database lokal SQLite (<code>ekyc_audit.db</code>) sehingga layanan verifikasi nasabah tidak pernah terhenti (High Availability 99.99%).', bullet_style))
story.append(Paragraph('&bull; <b>Penerbitan Sertifikat Audit PDF Bersegel QR Code:</b> Sistem secara instan menghasilkan sertifikat bukti kepatuhan digital yang memuat foto KTP berdampingan dengan foto selfie nasabah, skor FaceNet, dan QR Code verifikasi integritas data.', bullet_style))
story.append(Paragraph('&bull; <b>Ekspor Laporan Audit CSV untuk Pemeriksaan Regulator:</b> Portal admin menyediakan ekspor data berkala ke format CSV/Excel untuk pelaporan berkala ke OJK dan Bank Indonesia.', bullet_style))

story.append(PageBreak())

# ===========================================================================
# BAB 7: INTEGRASI PIPELINE OTOMASI WEBHOOK CORE BANKING
# ===========================================================================
story.append(Paragraph('BAB VII: INTEGRASI PIPELINE OTOMASI WEBHOOK CORE BANKING', h1_style))
story.append(Paragraph('Sistem e-KYC mendukung transformasi otomasi perbankan modern (Enterprise Automation Transformation) dengan menghubungkan hasil keputusan verifikasi langsung ke sistem Core Banking via Webhook:', body_style))
story.append(Paragraph('&bull; <b>Pengiriman Asinkron Non-Blocking (FastAPI BackgroundTasks):</b> Ketika nasabah lolos verifikasi (APPROVED), sistem merakit payload JSON terstandarisasi dan menembakkannya ke target URL Webhook (misal: platform otomasi n8n, Make.com, Zapier, atau API Core Banking internal) di thread latar belakang tanpa menambah latensi respons pada antarmuka nasabah.', bullet_style))
story.append(Paragraph('&bull; <b>Format Skema Payload Resmi:</b>', body_style))

# Code Block Table
json_sample = """{
  "event": "identity_verified",
  "timestamp": "2026-09-03T18:00:00Z",
  "data": {
    "nik": "317101******0001",
    "nama": "BUDI SANTOSO",
    "alamat": "JL. MERDEKA BARAT NO. 10, JAKARTA PUSAT",
    "status_validasi": "VALID"
  }
}"""
t_code = Table([[Paragraph(f'<font face="Courier" size="7.5">{json_sample.replace(chr(10), "<br/>").replace(" ", "&nbsp;")}</font>', body_style)]], colWidths=[520])
t_code.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#0f172a')),
    ('TEXTCOLOR', (0,0), (-1,-1), colors.HexColor('#38bdf8')),
    ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#334155')),
    ('TOPPADDING', (0,0), (-1,-1), 6),
    ('BOTTOMPADDING', (0,0), (-1,-1), 6),
    ('LEFTPADDING', (0,0), (-1,-1), 10),
]))
story.append(t_code)
story.append(Spacer(1, 6))

story.append(Paragraph('&bull; <b>Instruksi Otomatisasi (Aktivasi Tabungan Instan):</b> Sinyal Webhook memicu instruksi <code>ACTIVATE_SAVINGS_ACCOUNT</code>, mencetak nomor rekening virtual, dan mengaktifkan mobile banking secara nir-sentuh (zero touch onboarding).', bullet_style))
story.append(Paragraph('&bull; <b>Tabel Log Webhook MySQL (webhook_logs):</b> Seluruh rekaman transmisi data, kode respons HTTP (200 OK), dan stempel waktu pengiriman diarsipkan secara rapi dan dapat ditinjau langsung di portal admin.', bullet_style))

# ===========================================================================
# BAB 8: PROTOKOL ESKALASI FRAUD & WATCHLIST BLACKLIST
# ===========================================================================
story.append(Paragraph('BAB VIII: PROTOKOL ESKALASI PENIPUAN &amp; DAFTAR HITAM (BLACKLIST)', h1_style))
story.append(Paragraph('Jika terjadi kegagalan verifikasi dengan salah satu indikasi penipuan (REJECTED), staf reviewer wajib menerapkan prosedur standar operasional (SOP) berikut:', body_style))
story.append(Paragraph('1. <b>Penguncian Akses Seketika:</b> Sistem otomatis menggagalkan pembukaan rekening dan menolak penerbitan kartu debit instan.', bullet_style))
story.append(Paragraph('2. <b>Inspeksi Forensik Visual di Portal Admin (/admin):</b> Petugas staf kepatuhan membuka portal admin terlindungi (login akun admin) untuk membandingkan pasfoto KTP dengan foto selfie secara berdampingan.', bullet_style))
story.append(Paragraph('3. <b>Eskalasi ke Unit AML (Anti-Money Laundering):</b> Bila terbukti ada unsur sindikat pemalsuan identitas, data nomor NIK dimasukkan ke dalam <i>Watchlist Blacklist Perbankan</i> dan dilaporkan ke Pusat Pelaporan dan Analisis Transaksi Keuangan (PPATK).', bullet_style))
story.append(Paragraph('4. <b>Pencetakan Berkas Forensik PDF:</b> Petugas mengunduh Sertifikat Audit e-KYC resmi sebagai barang bukti berkas penyelidikan aparat penegak hukum.', bullet_style))

# Signatures Table
story.append(Spacer(1, 10))
sig_data = [
    [Paragraph('<b>Disetujui Oleh:</b><br/>Direktur Kepatuhan &amp; Manajemen Risiko<br/>Bank Nusantara Digital Tbk.<br/><br/><br/><b>(Dr. Hendra Gunawan, S.H., LL.M.)</b>', body_style),
     Paragraph('<b>Diverifikasi Oleh:</b><br/>Kepala Divisi AI &amp; Keamanan Siber<br/>Direktorat Audit TI Otoritas Jasa Keuangan<br/><br/><br/><b>(Ir. Bambang Sudiro, M.Sc., CISA)</b>', body_style)]
]
t_sig = Table(sig_data, colWidths=[260, 260])
t_sig.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f8fafc')),
    ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#cbd5e1')),
    ('TOPPADDING', (0,0), (-1,-1), 6),
    ('BOTTOMPADDING', (0,0), (-1,-1), 6),
]))
story.append(t_sig)

doc.build(story, canvasmaker=NumberedCanvas)
print('Master Compliance PDF successfully created at:', pdf_path)

# Verify with PyMuPDF fitz
import fitz
f_doc = fitz.open(pdf_path)
print(f'Total Pages Generated: {len(f_doc)}')
for i, p in enumerate(f_doc):
    print(f'Page {i+1} characters: {len(p.get_text())}')
