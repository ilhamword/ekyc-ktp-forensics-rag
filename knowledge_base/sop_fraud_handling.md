# Standar Operasional Prosedur (SOP) Penanganan Fraud e-KYC Perbankan

## 1. Klasifikasi Status Keputusan Sistem e-KYC
Sistem e-KYC menghasilkan empat kategori status verifikasi:
1. **APPROVED**: Seluruh validasi lolos (NIK konsisten, biometrik cocok, liveness terkonfirmasi, dan integritas dokumen sah). Sinyal aktivasi akun langsung dikirim via Webhook ke Core Banking.
2. **REJECTED (Biometric Fraud)**: Struktur biometrik wajah selfie tidak cocok dengan pasfoto KTP (Jarak L2 > 0.85). Indikasi penggunaan kartu identitas orang lain.
3. **REJECTED (Spoofing Detected)**: Wajah selfie gagal melewati tantangan kedipan atau tekstur kulit mencerminkan layar monitor/foto cetak kertas.
4. **REJECTED (Tampered Document)**: Analisis ELA mendeteksi ketidakkonsistenan kompresi piksel, diduga hasil manipulasi digital (Photoshop).
5. **REJECTED (NIK Mismatch)**: Digit tanggal lahir pada nomor NIK tidak sinkron dengan tanggal lahir fisik pada kartu KTP.

## 2. Prosedur Eskalasi Kasus Penipuan (Fraud Escalation Protocol)
Jika terjadi penolakan dengan status REJECTED:
- **Tindakan Otomatis**: Sistem secara otomatis memblokir pembukaan rekening tabungan dan menolak pembuatan kartu debit instan.
- **Tindakan Staf Kepatuhan**: 
  1. Staf membuka portal `/admin` dan memeriksa detail transaksi pada tabel Audit Trail.
  2. Staf membandingkan pasfoto KTP berdampingan dengan foto selfie nasabah.
  3. Jika terbukti ada unsur penipuan terencana (*Syndicate Fraud*), NIK nasabah dimasukkan ke dalam daftar hitam (*Blacklist Watchlist*).
  4. Unduh berkas **Sertifikat Audit PDF Resmi** sebagai barang bukti forensik digital.

## 3. Integrasi Pipeline Otomasi Webhook Core Banking
Sistem e-KYC terintegrasi dengan arsitektur Enterprise Automation:
- **Event `identity_verified`**: Dikirimkan secara asinkron (non-blocking) ke URL Webhook (misal: platform n8n, Make.com, atau API Core Banking).
- **Instruksi `ACTIVATE_SAVINGS_ACCOUNT`**: Dijalankan hanya jika transaksi berstatus APPROVED.
- **Log Webhook**: Setiap payload dan status HTTP response tersimpan di tabel `webhook_logs` MySQL untuk audit jejak rekam.

## 4. Penanganan Kualitas Citra (Quality Gate), Foto Buram/Silau & Status MANUAL_REVIEW
Tidak semua kendala foto KTP atau selfie langsung berujung penolakan fraud permanen. Sistem memisahkan kendala kualitas akuisisi kamera dengan indikasi manipulasi/penipuan:
- **Perbedaan `REJECTED` vs `MANUAL_REVIEW`:**
  1. **Langsung `REJECTED`:** Jika terdeteksi manipulasi digital ELA (`Tampered Document`), layar HP/foto cetak pada Passive/2D FFT Moiré Liveness (`Spoofing Detected`), wajah tidak cocok (`L2 > 0.85` / `Biometric Fraud`), atau ketidaksesuaian matematis NIK & wilayah Kemendagri (`NIK Mismatch` / `Region Mismatch`).
  2. **Masuk `MANUAL_REVIEW`:** Jika citra KTP mengalami kendala kualitas pada **Pre-Inference Quality Gate** (foto buram / *blur*, pantulan cahaya / *glare* laminasi, atau pencahayaan *over/underexposure*), atau jika kemiripan wajah berada di zona abu-abu (`0.62 < L2 <= 0.85`).
- **Tindak Lanjut & Investigasi Hermes Diagnostic Agent:** Saat status `MANUAL_REVIEW` atau `REJECTED`, Hermes Diagnostic Agent otomatis mengevaluasi akar masalah dan memberi rekomendasi (`REQUEST_RECAPTURE` untuk foto ulang tanpa blur/kilau flash, `MANUAL_APPROVE_CANDIDATE`, `ESCALATE_FRAUD_REVIEW`, atau `REJECT_AND_WATCHLIST`) dengan rujukan **POJK No. 8 Tahun 2023 Pasal 21** dan **POJK No. 11/POJK.03/2022 Pasal 54 ayat (2)**. Keputusan final persetujuan atau penolakan tetap dilakukan oleh reviewer manusia (`kyc_reviewer` / `system_admin`).
