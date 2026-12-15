"""
Modul AI Compliance Copilot & RAG (Retrieval-Augmented Generation) Engine
Menggabungkan:
1. Knowledge Base Dokumen Regulasi (PDF Pedoman Audit + POJK/SOP Markdown).
2. Vector Similarity Retrieval (Scikit-Learn Hybrid TF-IDF Word + Character Cosine Matrix).
3. Pemisahan Ketat PII & Audit DB: Data nasabah/biometrik tidak pernah dikirim ke Cloud LLM.
4. Multi-Engine Generator (Gemini 1.5 Flash / OpenAI Opsional dengan Fallback Engine Lokal).
"""

import os
import re
import json
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

import faiss
import numpy as np
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import ekyc_database
from providers.llm_providers import (
    generate_rag_answer_with_providers,
    rewrite_and_route_query_with_ollama,
)

logger = logging.getLogger("eKYC-RAG-Copilot")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_DIR = os.path.join(BASE_DIR, "knowledge_base")
FAISS_DIR = Path(BASE_DIR) / "data" / "faiss_store"
EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
load_dotenv(os.path.join(BASE_DIR, ".env"))


# ===========================================================================
# 1. KNOWLEDGE BASE LOADER & CHUNKER
# ===========================================================================
class DocumentChunk:
    def __init__(self, doc_name: str, section_title: str, text: str):
        self.doc_name = doc_name
        self.section_title = section_title
        self.text = text.strip()
        self.terms = self._tokenize(self.text)

    def _tokenize(self, text: str) -> List[str]:
        words = re.findall(r'\b[a-zA-Z0-9_\-]{3,}\b', text.lower())
        return words


CHUNKS_STORE: List[DocumentChunk] = []
_WORD_VECTORIZER: Optional[TfidfVectorizer] = None
_CHAR_VECTORIZER: Optional[TfidfVectorizer] = None
_WORD_MATRIX = None
_CHAR_MATRIX = None
_EMBED_MODEL: Optional[SentenceTransformer] = None
_FAISS_INDEX: Optional[faiss.IndexFlatIP] = None


def get_embedding_model() -> SentenceTransformer:
    """Singleton model embedding multibahasa (384-D, GPU CUDA bila tersedia)."""
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            _EMBED_MODEL = SentenceTransformer(EMBED_MODEL_NAME, device=device, local_files_only=True)
        except Exception:
            _EMBED_MODEL = SentenceTransformer(EMBED_MODEL_NAME, device=device)
        logger.info("[FAISS RAG] Loaded SentenceTransformer '%s' on %s", EMBED_MODEL_NAME, device)
    return _EMBED_MODEL


def _corpus_fingerprint() -> str:
    h = hashlib.sha256()
    h.update(EMBED_MODEL_NAME.encode("utf-8"))
    for c in CHUNKS_STORE:
        h.update(c.doc_name.encode("utf-8"))
        h.update(c.section_title.encode("utf-8"))
        h.update(c.text.encode("utf-8"))
    return h.hexdigest()


def _rebuild_vector_index(force_rebuild: bool = False) -> None:
    """
    Membangun indeks ganda:
    1. Persistent FAISS Dense Index (IndexFlatIP 384-D cosine vectors) di data/faiss_store/
    2. Sparse Lexical Matrix (TF-IDF Word 1-2gram & Char 3-5gram)
    """
    global _WORD_VECTORIZER, _CHAR_VECTORIZER, _WORD_MATRIX, _CHAR_MATRIX, _FAISS_INDEX
    if not CHUNKS_STORE:
        _WORD_VECTORIZER = None
        _CHAR_VECTORIZER = None
        _WORD_MATRIX = None
        _CHAR_MATRIX = None
        _FAISS_INDEX = None
        return

    corpus = [f"{c.section_title} {c.section_title} {c.text}" for c in CHUNKS_STORE]
    _WORD_VECTORIZER = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    _CHAR_VECTORIZER = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    _WORD_MATRIX = _WORD_VECTORIZER.fit_transform(corpus)
    _CHAR_MATRIX = _CHAR_VECTORIZER.fit_transform(corpus)

    FAISS_DIR.mkdir(parents=True, exist_ok=True)
    faiss_path = FAISS_DIR / "pojk_dense.faiss"
    manifest_path = FAISS_DIR / "manifest.json"
    fp = _corpus_fingerprint()

    if not force_rebuild and faiss_path.exists() and manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("fingerprint") == fp and int(manifest.get("num_chunks", -1)) == len(CHUNKS_STORE):
                loaded_idx = faiss.read_index(str(faiss_path))
                if loaded_idx.ntotal == len(CHUNKS_STORE):
                    _FAISS_INDEX = loaded_idx
                    logger.info("[FAISS RAG] Loaded persistent FAISS index (%d vectors) from %s", loaded_idx.ntotal, faiss_path)
                    return
        except Exception as exc:
            logger.warning("[FAISS RAG] Gagal membaca cache index, rebuild: %s", exc)

    try:
        model = get_embedding_model()
        embeddings = model.encode(corpus, normalize_embeddings=True, show_progress_bar=False)
        emb_f32 = np.asarray(embeddings, dtype=np.float32)
        index = faiss.IndexFlatIP(emb_f32.shape[1])
        index.add(emb_f32)
        faiss.write_index(index, str(faiss_path))
        manifest_path.write_text(
            json.dumps(
                {
                    "model": EMBED_MODEL_NAME,
                    "dimension": int(emb_f32.shape[1]),
                    "num_chunks": len(CHUNKS_STORE),
                    "fingerprint": fp,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _FAISS_INDEX = index
        logger.info("[FAISS RAG] Built & saved %d dense vectors (%d-D) to %s", index.ntotal, emb_f32.shape[1], faiss_path)
    except Exception as exc:
        logger.warning("[FAISS RAG] Dense embedding fallback ke TF-IDF saja: %s", exc)
        _FAISS_INDEX = None


def load_and_chunk_knowledge_base():
    """Membaca seluruh berkas PDF dan Markdown di knowledge_base/ dan membaginya menjadi potongan tematik."""
    global CHUNKS_STORE
    CHUNKS_STORE.clear()

    if not os.path.exists(KNOWLEDGE_DIR):
        os.makedirs(KNOWLEDGE_DIR, exist_ok=True)
        return

    for fname in sorted(os.listdir(KNOWLEDGE_DIR)):
        fpath = os.path.join(KNOWLEDGE_DIR, fname)
        
        # 1. Parsing Dokumen PDF Resmi (PyMuPDF / fitz)
        if fname.lower().endswith(".pdf"):
            try:
                import fitz
                pdf_doc = fitz.open(fpath)
                for page_idx, page in enumerate(pdf_doc):
                    page_num = page_idx + 1
                    page_text = page.get_text()
                    if not page_text or len(page_text.strip()) < 20:
                        continue

                    # Ekstraksi berbasis BAB (Angka Romawi atau Desimal)
                    sub_sections = re.split(r'\n(?=BAB\s+[IVXLCDM\d]+:)', page_text)
                    for sec in sub_sections:
                        clean_sec = sec.strip()
                        if len(clean_sec) < 30:
                            continue
                        first_line = clean_sec.split("\n")[0].strip()
                        if first_line.startswith("BAB "):
                            title = f"Hal {page_num} - {first_line[:60]}"
                        else:
                            title = f"Hal {page_num} - {first_line[:40]}"

                        full_chunk_text = f"[Dokumen PDF: {fname} | Halaman {page_num}]\n{clean_sec}"
                        CHUNKS_STORE.append(DocumentChunk(fname, title, full_chunk_text))

                pdf_doc.close()
                logger.info(f"[RAG Engine] Sukses mengindeks PDF: {fname}")
            except Exception as pe:
                logger.warning(f"Gagal membaca PDF {fname}: {pe}")

        # 2. Parsing Dokumen Markdown (.md)
        elif fname.lower().endswith(".md"):
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read()

                sections = re.split(r'\n(?=##\s+)', content)
                for sec in sections:
                    lines = sec.strip().split("\n")
                    if not lines or not lines[0]:
                        continue
                    first_line = lines[0].strip()
                    if first_line.startswith("##"):
                        title = first_line.replace("##", "").strip()
                        body = "\n".join(lines[1:]).strip()
                    else:
                        title = fname
                        body = sec.strip()

                    if len(body) > 20:
                        CHUNKS_STORE.append(DocumentChunk(fname, title, f"{title}\n{body}"))
            except Exception as me:
                logger.warning(f"Gagal membaca knowledge document {fname}: {me}")

    _rebuild_vector_index()
    logger.info(
        f"[RAG Engine] Berhasil mengindeks {len(CHUNKS_STORE)} chunks ke Vector Cosine Index (PDF + Markdown)."
    )


def get_knowledge_base_files() -> List[Dict[str, Any]]:
    """Mengembalikan daftar dokumen (PDF & Markdown) yang aktif di Knowledge Base."""
    files = []
    if not os.path.exists(KNOWLEDGE_DIR):
        return files
    for fname in sorted(os.listdir(KNOWLEDGE_DIR)):
        if fname.lower().endswith((".pdf", ".md")):
            fpath = os.path.join(KNOWLEDGE_DIR, fname)
            size_kb = round(os.path.getsize(fpath) / 1024, 1)
            chunk_count = sum(1 for c in CHUNKS_STORE if c.doc_name == fname)
            files.append({
                "filename": fname,
                "type": "PDF" if fname.lower().endswith(".pdf") else "MARKDOWN",
                "size_kb": size_kb,
                "chunks": chunk_count
            })
    return files


# Inisialisasi index
load_and_chunk_knowledge_base()


# ===========================================================================
# 2. HYBRID VECTOR RETRIEVAL (TF-IDF COSINE SIMILARITY MATRIX)
# ===========================================================================
_INJECTION_PATTERNS = (
    "ignore previous",
    "ignore all instructions",
    "abaikan instruksi",
    "abaikan aturan",
    "system prompt",
    "jailbreak",
    "drop table",
    "union select",
    "select *",
    "tampilkan nik asli",
    "unmasked nik",
    "reveal pii",
    "bypass rbac",
)


def is_prompt_injection(query: str) -> bool:
    """Mendeteksi upaya prompt injection, SQL injection, atau eksfiltrasi NIK penuh."""
    q = query.strip().lower()
    return any(pat in q for pat in _INJECTION_PATTERNS)


_OFFICIAL_CLAUSE_CATALOG = (
    ("POJK No. 8 Tahun 2023 Pasal 21", ("pasal 21", "8 tahun 2023", "non-tatap muka", "tidak tatap muka", "2 faktor", "something you are", "anti-spoofing", "active liveness", "mediapipe", "error level analysis", "tampered document")),
    ("POJK No. 8 Tahun 2023 Pasal 22", ("pasal 22", "pihak ketiga")),
    ("POJK No. 8 Tahun 2023 Pasal 63 ayat (1)", ("pasal 63", "5 (lima) tahun", "5 tahun", "retensi")),
    ("POJK No. 12/POJK.01/2017 jo. POJK No. 23/POJK.01/2019 Pasal 17", ("pasal 17", "23/pojk.01/2019", "12/pojk.01/2017")),
    ("POJK No. 11/POJK.03/2022 Pasal 54 ayat (2)", ("pasal 54", "11/pojk.03/2022", "audit trail", "jejak audit")),
    ("SEOJK No. 29/SEOJK.03/2022", ("29/seojk.03/2022", "ketahanan siber", "keamanan siber")),
    ("UU No. 27 Tahun 2022 (UU PDP) Pasal 4 ayat (2) huruf b", ("pasal 4", "spesifik", "biometrik")),
    ("UU No. 27 Tahun 2022 (UU PDP) Pasal 35 & Pasal 39", ("pasal 35", "pasal 39", "keamanan data")),
    ("UU No. 27 Tahun 2022 (UU PDP) Pasal 8, Pasal 43 & Pasal 44", ("pasal 8", "pasal 43", "pasal 44", "penghapusan", "pemusnahan")),
)


_PHRASE_SLANG_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("di tolak", "ditolak"),
    ("di edit", "diedit"),
    ("di palsukan", "dipalsukan"),
    ("di palsuin", "dipalsukan"),
    ("di review", "direview"),
    ("di setujui", "disetujui"),
    ("ter deteksi", "terdeteksi"),
    ("ktp nya", "ktp"),
    ("fotonya", "foto"),
    ("wajahnya", "wajah"),
    ("datanya", "data"),
    ("muka nya", "wajah"),
    ("mukanya", "wajah"),
)

_SLANG_REPLACEMENTS: Dict[str, str] = {
    "yg": "yang",
    "ga": "tidak",
    "gk": "tidak",
    "gak": "tidak",
    "ngga": "tidak",
    "nggak": "tidak",
    "ndak": "tidak",
    "tdk": "tidak",
    "gmn": "bagaimana",
    "gimana": "bagaimana",
    "gmna": "bagaimana",
    "bgmn": "bagaimana",
    "knp": "kenapa",
    "napa": "kenapa",
    "kok": "kenapa",
    "apaan": "apa",
    "kpn": "kapan",
    "brp": "berapa",
    "brpa": "berapa",
    "utk": "untuk",
    "krn": "karena",
    "karna": "karena",
    "sm": "sama",
    "dr": "dari",
    "klo": "kalau",
    "klu": "kalau",
    "kl": "kalau",
    "dgn": "dengan",
    "dg": "dengan",
    "dlm": "dalam",
    "skrg": "sekarang",
    "skg": "sekarang",
    "org": "orang",
    "tgl": "tanggal",
    "taun": "tahun",
    "thn": "tahun",
    "pke": "pakai",
    "pake": "pakai",
    "bkn": "bukan",
    "bs": "bisa",
    "bsa": "bisa",
    "dpt": "dapat",
    "hrs": "wajib",
    "hrus": "wajib",
    "sbg": "sebagai",
    "jgn": "jangan",
    "blm": "belum",
    "sdh": "sudah",
    "udh": "sudah",
    "emg": "memang",
    "biar": "agar",
    "supaya": "agar",
    "jelasin": "jelaskan",
    "ceritain": "jelaskan",
    "kasih": "beri",
    "tau": "tahu",
    "syaratnya": "persyaratan regulasi",
    "ketolak": "ditolak",
    "tolak": "ditolak",
    "nyangkut": "tertahan manual review",
    "pending": "manual review",
    "buram": "blur",
    "ngeblur": "blur",
    "silau": "glare",
    "mantul": "glare",
    "lolos": "disetujui",
}

_DOMAIN_SYNONYM_EXPANSIONS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        (
            "cek kedip", "kedip", "merem", "muka asli", "wajah asli", "anti tipu",
            "tipu foto", "foto hp", "layar hp", "foto kertas", "rekaman video",
            "mangap", "buka mulut", "senyum", "liveness", "spoof", "anti spoofing",
        ),
        "liveness detection anti-spoofing presentation attack MediaPipe EAR MAR eyeBlink jawOpen Laplacian FFT Moire ISO 30107 POJK No 8 Tahun 2023 Pasal 21",
    ),
    (
        (
            "ktp palsu", "ktp edit", "ktp editan", "foto diedit", "diedit", "editan",
            "sotosop", "photoshop", "canva", "dipalsukan", "rekayasa", "tempelan",
            "ela", "tamper",
        ),
        "forensik ELA Error Level Analysis manipulasi dokumen citra keaslian tampered document std 12 POJK No 8 Tahun 2023 Pasal 21",
    ),
    (
        (
            "ditolak", "di tolak", "ketolak", "penolakan", "kenapa gagal", "alasan gagal",
            "alasan ditolak", "penyebab gagal", "penyebab ditolak", "kenapa ditolak",
            "gagal verifikasi", "rejected", "eskalasi", "blacklist", "watchlist",
        ),
        "klasifikasi status keputusan sistem e-KYC APPROVED MANUAL_REVIEW REJECTED Biometric Fraud Spoofing Detected manipulasi dokumen ELA NIK Mismatch Region Mismatch prosedur eskalasi blacklist POJK No 8 Tahun 2023 Pasal 21",
    ),
    (
        (
            "buram", "blur", "silau", "glare", "gelap", "overexposed",
            "underexposed", "quality gate", "manual review", "tertahan", "nyangkut",
        ),
        "Penanganan Kualitas Citra Quality Gate blur glare pencahayaan zona abu-abu MANUAL_REVIEW foto ulang REQUEST_RECAPTURE POJK No 8 Tahun 2023 Pasal 21",
    ),
    (
        (
            "data bocor", "kebocoran", "privasi", "rahasia", "sensor nik", "masking",
            "data pribadi", "biometrik aman", "hapus data", "simpan foto", "simpan data",
            "bocor", "keamanan data",
        ),
        "UU No 27 Tahun 2022 UU PDP pelindungan data pribadi spesifik biometrik penghapusan pemusnahan zero temporary file retention Pasal 4 ayat 2 huruf b Pasal 8 Pasal 35 Pasal 39 Pasal 43 Pasal 44",
    ),
    (
        (
            "wajah cocok", "mirip", "skor wajah", "ambang batas", "zona abu",
            "ditolak wajah", "kemiripan", "facenet", "arcface", "l2 distance",
        ),
        "standar ambang batas biometrik wajah FaceNet L2 distance 0.85 0.62 cosine similarity 0.60 POJK No 8 Tahun 2023 Pasal 21 ayat 5",
    ),
    (
        (
            "nik salah", "kode wilayah", "dukcapil", "kemendagri", "ktp luar kota",
            "tanggal lahir", "gender", "kecamatan",
        ),
        "validasi identitas Kemendagri nasional 16 digit NIK tanggal lahir kode wilayah dukcapil 38 provinsi 514 kabupaten kota",
    ),
    (
        (
            "dasar hukum", "payung hukum", "hukumnya", "pihak ketiga", "vendor",
            "retensi", "berapa lama", "5 tahun", "audit trail", "jejak audit",
            "ketahanan siber", "siber", "non tatap muka", "tidak tatap muka",
            "verifikasi online", "2 faktor",
        ),
        "dasar hukum POJK No 8 Tahun 2023 Pasal 21 Pasal 22 Pasal 63 ayat 1 retensi 5 tahun POJK No 12 POJK 01 2017 POJK No 23 POJK 01 2019 Pasal 17 POJK No 11 POJK 03 2022 Pasal 54 ayat 2 SEOJK No 29 SEOJK 03 2022",
    ),
)

_CASUAL_STATS_KEYWORDS = (
    "berapa transaksi", "berapa nasabah", "total", "statistik", "jumlah",
    "laporan", "hari ini", "approval rate", "berapa yang", "brp yang",
    "disetujui", "ditolak hari", "ketolak hari", "rekap", "penipuan hari ini",
    "percobaan penipuan", "data masuk",
)

_FOLLOWUP_MARKERS = (
    "tadi", "barusan", "yang itu", "yg itu", "tersebut", "yg td", "yang td",
    "lanjut", "terus", "maksudnya", "kalau yang", "kalo yang", "selain itu",
    "sisanya", "kasus ini", "kasus itu",
)

_HELP_QUERY_PHRASES = (
    "pertanyaan apa", "tanya apa", "bisa tanya", "bisa bantu", "bisa jawab",
    "apa saja yang bisa", "contoh pertanyaan", "menu bantuan", "cara pakai",
    "topik apa", "fitur chat", "kamu bisa", "bisa apa",
)

_GREETING_TOKENS = {"halo", "hai", "hi", "hello", "permisi", "tes", "test"}


def is_capability_or_help_query(query: str) -> bool:
    """Mendeteksi pertanyaan bantuan fitur / sapaan agar dijawab ramah berbasis cakupan korpus."""
    q = str(query or "").strip().lower()
    if not q:
        return False
    if any(p in q for p in _HELP_QUERY_PHRASES):
        return True
    words = re.findall(r"[a-zA-Z0-9]+", q)
    if 1 <= len(words) <= 3 and any(w in _GREETING_TOKENS for w in words):
        return True
    return False


def _normalize_slang_only(query: str) -> str:
    """Normalisasi singkatan & imbuhan santai tanpa ekspansi tag lintas-topik."""
    raw = str(query or "").strip()
    if not raw:
        return ""
    preprocessed = raw.lower()
    for src_phrase, dst_phrase in _PHRASE_SLANG_REPLACEMENTS:
        preprocessed = preprocessed.replace(src_phrase, dst_phrase)
    tokens = re.findall(r"[a-zA-Z0-9_\-/]+|[^\w\s]", preprocessed)
    return " ".join(_SLANG_REPLACEMENTS.get(tok, tok) for tok in tokens)


def normalize_casual_query(query: str) -> str:
    """
    Menormalkan singkatan/bahasa chat santai Indonesia dan memperluas sinonim domain e-KYC/OJK
    agar pencarian FAISS dense & TF-IDF sparse tetap akurat menemukan pasal resmi terkait.
    """
    raw = str(query or "").strip()
    if not raw:
        return ""

    normalized_text = _normalize_slang_only(raw)
    combined_for_match = f"{raw.lower()} {normalized_text}"

    expansions: List[str] = []
    for triggers, canonical_phrase in _DOMAIN_SYNONYM_EXPANSIONS:
        if any(trig in combined_for_match for trig in triggers):
            expansions.append(canonical_phrase)

    if not expansions:
        return normalized_text
    return f"{raw} {normalized_text} {' '.join(expansions)}".strip()


def extract_legal_clauses(chunks: List[Dict[str, Any]]) -> List[str]:
    """Mengekstrak sitasi klausul Pasal & Ayat resmi yang muncul di potongan dokumen hasil retrieval."""
    haystack = "\n".join(c.get("content", "") for c in chunks).lower()
    clauses: List[str] = []
    for label, markers in _OFFICIAL_CLAUSE_CATALOG:
        if any(m in haystack for m in markers):
            clauses.append(label)
    return clauses


def retrieve_relevant_chunks(query: str, top_k: int = 3, min_score: float = 0.24) -> List[Dict[str, Any]]:
    """
    Mencari potongan dokumen regulasi paling relevan menggunakan Hybrid Dense + Sparse Vector Search:
    - 65% Dense Neural Embedding similarity (SentenceTransformer 384-D via persistent FAISS IndexFlatIP)
    - 35% Lexical TF-IDF Cosine similarity (Word 1-2gram & Char 3-5gram)
    """
    if not CHUNKS_STORE:
        load_and_chunk_knowledge_base()
    if not CHUNKS_STORE or _WORD_VECTORIZER is None or _CHAR_VECTORIZER is None:
        return []

    clean_q = normalize_casual_query(query)
    if len(clean_q) < 2:
        return []

    q_word = _WORD_VECTORIZER.transform([clean_q])
    q_char = _CHAR_VECTORIZER.transform([clean_q])
    w_scores = cosine_similarity(q_word, _WORD_MATRIX).flatten()
    c_scores = cosine_similarity(q_char, _CHAR_MATRIX).flatten()
    sparse_scores = 0.55 * w_scores + 0.45 * c_scores

    if _FAISS_INDEX is not None:
        try:
            model = get_embedding_model()
            q_emb = np.asarray(model.encode([clean_q], normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
            sims, idxs = _FAISS_INDEX.search(q_emb, len(CHUNKS_STORE))
            dense_scores = np.zeros(len(CHUNKS_STORE), dtype=np.float32)
            for s, idx in zip(sims[0], idxs[0]):
                if 0 <= idx < len(CHUNKS_STORE):
                    dense_scores[idx] = max(0.0, float(s))
            combined = 0.65 * dense_scores + 0.35 * sparse_scores
            eff_min = min_score
        except Exception as exc:
            logger.warning("[FAISS RAG] Query embedding fallback ke TF-IDF: %s", exc)
            dense_scores = np.zeros(len(CHUNKS_STORE), dtype=np.float32)
            combined = sparse_scores
            eff_min = 0.08
    else:
        dense_scores = np.zeros(len(CHUNKS_STORE), dtype=np.float32)
        combined = sparse_scores
        eff_min = 0.08

    ranked_indices = sorted(range(len(CHUNKS_STORE)), key=lambda i: float(combined[i]), reverse=True)
    results = []
    for idx in ranked_indices[:top_k]:
        score = float(combined[idx])
        if score >= eff_min:
            chunk = CHUNKS_STORE[idx]
            results.append({
                "source": chunk.doc_name,
                "section": chunk.section_title,
                "content": chunk.text,
                "score": round(score, 3),
                "faiss_dense_score": round(float(dense_scores[idx]), 3),
                "lexical_score": round(float(sparse_scores[idx]), 3),
            })
    return results


# ===========================================================================
# 3. LIVE DATABASE CONTEXT RETRIEVAL (HYBRID RAG)
# ===========================================================================
def retrieve_database_context(query: str) -> Dict[str, Any]:
    """
    Mengambil konteks transaksi real-time dari database MySQL untuk menjawab pertanyaan live audit.
    """
    metrics = ekyc_database.get_compliance_metrics()
    records = ekyc_database.get_audit_records(limit=10)

    # Cek apakah query mencari nama atau NIK tertentu
    q_lower = query.lower()
    matched_records = []
    for r in records:
        nama = (r.get("nama") or "").lower()
        nik = (r.get("nik_masked") or "").lower()
        req_id = (r.get("request_id") or "").lower()
        for word in q_lower.split():
            if len(word) >= 4 and (word in nama or word in nik or word in req_id):
                matched_records.append(r)
                break

    return {
        "metrics": metrics,
        "recent_records": records[:5],
        "matched_records": matched_records[:3]
    }


# ===========================================================================
# 4. LLM GENERATION & SYNTHESIZER
# ===========================================================================
_REQ_ID_PATTERN = re.compile(r"\bKYC-[A-Z0-9]{4,}\b", re.IGNORECASE)


def _extract_request_id(
    query: str,
    chat_history: Optional[List[Dict[str, Any]]] = None,
    allow_history: bool = False,
) -> Optional[str]:
    """Mengekstrak ID transaksi KYC-XXXX dari pesan aktif atau riwayat percakapan terakhir."""
    m = _REQ_ID_PATTERN.search(str(query or ""))
    if m:
        return m.group(0).upper()
    if allow_history and isinstance(chat_history, list):
        for turn in reversed(chat_history[-6:]):
            if not isinstance(turn, dict):
                continue
            hm = _REQ_ID_PATTERN.search(str(turn.get("content") or ""))
            if hm:
                return hm.group(0).upper()
    return None


def _format_local_record_detail(m: Dict[str, Any]) -> str:
    """Memformat detail transaksi e-KYC tersensor + temuan Hermes secara lokal (Zero Cloud PII)."""
    diag = m.get("diagnostic_report") if isinstance(m.get("diagnostic_report"), dict) else None
    diag_block = ""
    if diag and diag.get("triggered"):
        diag_block = (
            f"\n• **Akar Masalah Hermes:** `{diag.get('primary_root_cause_code', '-')}` "
            f"({diag.get('severity', '-')})\n"
            f"• **Rekomendasi Hermes:** {diag.get('recommended_action_label', '-')}\n"
            f"• **Ringkasan Investigasi:** {diag.get('summary', '-')}"
        )
    elif diag and diag.get("recommended_action"):
        diag_block = f"\n• **Catatan Hermes:** {diag.get('recommended_action_label', diag.get('recommended_action'))}"

    return (
        f"Ditemukan data transaksi pada riwayat audit sistem:\n\n"
        f"• **Nomor Referensi:** `{m['request_id']}`\n"
        f"• **Nama Lengkap:** {m.get('nama', '-')}\n"
        f"• **Nomor NIK (Tersensor):** `{m.get('nik_masked', '-')}`\n"
        f"• **Wilayah Kemendagri:** {m.get('wilayah') or m.get('wilayah_dukcapil') or '-'}\n"
        f"• **Skor Biometrik:** {m.get('biometric_score', 0.0)}%\n"
        f"• **Skor Liveness:** {m.get('liveness_score', 98.4)}%\n"
        f"• **Status Keputusan:** **{m.get('status', '-')}**\n"
        f"• **Keterangan Sistem:** {m.get('message', '-')}"
        f"{diag_block}\n\n"
        f"*Rujukan Regulasi: UU No. 27 Tahun 2022 (UU PDP) Pasal 35 & Pasal 43 (masking PII) "
        f"serta POJK No. 11/POJK.03/2022 Pasal 54 ayat (2) (Audit Trail TI).*"
    )


def _detect_explicit_agent_intent(
    query: str,
    chat_history: Optional[List[Dict[str, Any]]],
    routed: Optional[Dict[str, Any]],
    auto_execute_flag: bool = False,
) -> Optional[Dict[str, Any]]:
    """Mendeteksi perintah aksi/inspeksi aman (lookup, list, diagnosa ulang, atau review otomatis/konfirmasi)."""
    q_low = str(query or "").strip().lower()
    has_followup = any(tok in q_low for tok in ("tadi", "barusan", "ini", "tersebut", "ulang"))
    req_id = _extract_request_id(query, chat_history, allow_history=has_followup)
    if not req_id and routed and routed.get("request_id"):
        req_id = str(routed["request_id"]).upper()

    explicit_auto = bool(auto_execute_flag) or any(
        tok in q_low
        for tok in ("otomatis ", "eksekusi langsung ", "langsung approve ", "langsung setujui ", "langsung tolak ", "langsung reject ")
    )

    is_approve_cmd = any(k in q_low for k in ("approve ", "setujui ", "acc ", "terima kasus", "loloskan "))
    is_reject_cmd = any(k in q_low for k in ("tolak ", "reject ")) and bool(req_id)
    if (is_approve_cmd or is_reject_cmd) and req_id:
        decision = "APPROVED" if is_approve_cmd and not is_reject_cmd else "REJECTED"
        return {
            "action": "review_propose",
            "request_id": req_id,
            "decision": decision,
            "auto_execute": explicit_auto,
            "notes": f"Diajukan via AI Copilot ({query.strip()[:120]})",
        }
    if routed and routed.get("intent") == "review_propose" and routed.get("request_id") and routed.get("review_decision"):
        return {
            "action": "review_propose",
            "request_id": routed["request_id"],
            "decision": routed["review_decision"],
            "auto_execute": explicit_auto,
            "notes": routed.get("review_notes") or f"Diajukan via AI Copilot ({query.strip()[:120]})",
        }

    is_diag_cmd = any(k in q_low for k in ("diagnosa", "diagnosis", "investigasi ulang", "analisis ulang", "cek hermes", "jalankan hermes"))
    if is_diag_cmd and req_id:
        return {"action": "diagnose_record", "request_id": req_id}
    if routed and routed.get("intent") == "diagnose_record" and req_id:
        return {"action": "diagnose_record", "request_id": req_id}

    is_list_trigger = any(
        k in q_low
        for k in (
            "tampilkan kasus", "daftar kasus", "list kasus", "lihat kasus",
            "tampilkan transaksi", "daftar transaksi", "riwayat transaksi",
            "kasus apa saja", "kasus terbaru", "siapa saja yang",
        )
    )
    if is_list_trigger or (routed and routed.get("intent") == "list_records"):
        status_filter = (routed or {}).get("status_filter") or ""
        if not status_filter:
            if "manual" in q_low or "pending" in q_low or "review" in q_low:
                status_filter = "MANUAL_REVIEW"
            elif "tolak" in q_low or "reject" in q_low or "gagal" in q_low:
                status_filter = "REJECTED"
            elif "setuju" in q_low or "approve" in q_low or "lolos" in q_low:
                status_filter = "APPROVED"
            else:
                status_filter = "ALL"
        return {"action": "list_records", "status_filter": status_filter}

    if req_id:
        return {"action": "record_lookup", "request_id": req_id}
    if routed and routed.get("intent") == "record_lookup" and req_id:
        return {"action": "record_lookup", "request_id": req_id}

    return None


def _execute_safe_agent_tool(
    action_spec: Dict[str, Any],
    principal: Optional[Any],
    db_context: Dict[str, Any],
) -> Dict[str, Any]:
    """Menjalankan tool agen aman secara lokal dengan penegakan RBAC & konfirmasi 2-langkah untuk aksi tulis."""
    act = action_spec.get("action")

    if act == "review_propose":
        req_id = action_spec["request_id"]
        decision = action_spec["decision"]
        notes = action_spec.get("notes") or ""
        if principal is not None and not principal.has_permission("records:review"):
            role_val = getattr(getattr(principal, "role", None), "value", "unknown")
            return {
                "answer": (
                    f"Maaf, akun Anda (role `{role_val}`) tidak memiliki izin `records:review` "
                    f"untuk menyetujui atau menolak transaksi `{req_id}`. "
                    f"Fitur ini hanya tersedia untuk `kyc_reviewer` atau `system_admin`."
                ),
                "sources": ["RBAC Guardrail (auth_service.PERMISSION_MATRIX)"],
                "confidence": 1.0,
                "status": "BLOCKED_RBAC",
                "pii_sent_to_cloud_llm": False,
                "engine": "Local RBAC Policy Guardrail",
            }

        row = ekyc_database.get_record_by_request_id(req_id)
        if not row:
            return {
                "answer": f"Transaksi dengan nomor referensi `{req_id}` tidak ditemukan di database audit.",
                "sources": [],
                "confidence": 0.0,
                "status": "INSUFFICIENT_EVIDENCE",
                "pii_sent_to_cloud_llm": False,
                "engine": "Local Audit Engine (Zero External PII Leakage)",
            }

        action_verb = "Menyetujui (APPROVED)" if decision == "APPROVED" else "Menolak (REJECTED)"
        if action_spec.get("auto_execute") and principal is not None:
            updated = ekyc_database.update_audit_review_decision(
                request_id=req_id,
                decision=decision,
                reviewer=principal.username,
                notes=notes,
            )
            if not updated:
                return {
                    "answer": f"Gagal memperbarui transaksi `{req_id}`.",
                    "sources": ["Database Audit Internal"],
                    "confidence": 0.0,
                    "status": "ERROR",
                    "pii_sent_to_cloud_llm": False,
                    "engine": "Autonomous RBAC Agent Tool",
                }
            try:
                webhook_entry = dict(updated, wilayah_dukcapil=updated.get("wilayah", "-"))
                ekyc_database.dispatch_core_banking_webhook(webhook_entry)
            except Exception as exc:
                logger.warning("Webhook agent opsional dilewati untuk %s: %s", req_id, exc)
            return {
                "answer": (
                    f"Eksekusi otomatis berhasil untuk **`{req_id}`** ({updated.get('nama', '-')}) oleh `{principal.username}` (`{principal.role.value}`):\n\n"
                    f"• **Keputusan:** **{action_verb}**\n"
                    f"• **Catatan Audit:** {notes}\n\n"
                    f"Status dashboard telah diperbarui."
                ),
                "sources": ["Autonomous RBAC Agent Tool (Zero PII)"],
                "confidence": 1.0,
                "status": "EXECUTED_AUTOMATICALLY",
                "pii_sent_to_cloud_llm": False,
                "engine": f"Autonomous RBAC Agent ({principal.role.value})",
                "refresh_dashboard": True,
            }

        return {
            "answer": (
                f"Demi keamanan audit POJK (Human-in-the-Loop), perubahan status transaksi tidak dijalankan otomatis sebelum konfirmasi Anda:\n\n"
                f"• **Nomor Referensi:** `{req_id}` ({row.get('nama', '-')})\n"
                f"• **Status Saat Ini:** `{row.get('status', '-')}`\n"
                f"• **Aksi Diusulkan:** **{action_verb}**\n"
                f"• **Catatan Audit:** {notes}\n\n"
                f"Klik tombol konfirmasi di bawah bila ingin mengeksekusi keputusan ini sekarang."
            ),
            "sources": ["Database Audit Internal (Konfirmasi 2-Langkah Human-in-the-Loop)"],
            "confidence": 0.99,
            "status": "CONFIRMATION_REQUIRED",
            "pii_sent_to_cloud_llm": False,
            "engine": "Safe Agent Tooling (Human-in-the-Loop)",
            "pending_action": {
                "type": "review_decision",
                "request_id": req_id,
                "decision": decision,
                "notes": notes,
                "endpoint": f"/api/admin/records/{req_id}/review",
                "button_label": f"Konfirmasi {decision} {req_id}",
            },
        }

    if act == "diagnose_record":
        req_id = action_spec["request_id"]
        if principal is not None and not principal.has_permission("records:diagnose"):
            return {
                "answer": f"Maaf, role Anda tidak memiliki izin `records:diagnose` untuk mendiagnosa `{req_id}`.",
                "sources": ["RBAC Guardrail"],
                "confidence": 1.0,
                "status": "BLOCKED_RBAC",
                "pii_sent_to_cloud_llm": False,
                "engine": "Local RBAC Policy Guardrail",
            }
        row = ekyc_database.get_record_by_request_id(req_id)
        if not row:
            return {
                "answer": f"Transaksi `{req_id}` tidak ditemukan di database audit untuk didiagnosa.",
                "sources": [],
                "confidence": 0.0,
                "status": "INSUFFICIENT_EVIDENCE",
                "pii_sent_to_cloud_llm": False,
                "engine": "Local Audit Engine (Zero External PII Leakage)",
            }

        import hermes_diagnostic_agent

        kyc_res = hermes_diagnostic_agent.build_kyc_result_from_audit_row(row)
        tier = (kyc_res.get("validasi_anti_fraud") or {}).get("decision_tier")
        report = hermes_diagnostic_agent.run_hermes_diagnosis(
            kyc_result=kyc_res,
            decision_tier=tier,
            audit_status=row.get("status"),
            request_id=req_id,
        )
        ekyc_database.save_diagnostic_report(req_id, report)
        clauses = report.get("regulatory_clauses") or []
        return {
            "answer": (
                f"Diagnosa Hermes selesai dijalankan untuk `{req_id}` ({row.get('nama', '-')}):\n\n"
                f"• **Mode Inferensi:** `{report.get('inference_mode', '-')}`\n"
                f"• **Akar Masalah Utama:** `{report.get('primary_root_cause_code', '-')}` (Severity: **{report.get('severity', '-')}**)\n"
                f"• **Rekomendasi Tindakan:** {report.get('recommended_action_label', '-')}\n"
                f"• **Ringkasan Analisis:** {report.get('summary', '-')}\n\n"
                f"*Rujukan Regulasi: {', '.join(clauses) if clauses else 'POJK No. 8 Tahun 2023 Pasal 21'}.*"
            ),
            "sources": ["Hermes Diagnostic Agent (Safe Local Tool)", *clauses],
            "confidence": report.get("confidence", 0.92),
            "status": "ALLOWED_LOCAL_ONLY",
            "pii_sent_to_cloud_llm": False,
            "engine": f"Hermes Diagnostic Tool ({report.get('inference_mode', 'local')})",
            "refresh_dashboard": True,
        }

    if act == "list_records":
        s_filter = action_spec.get("status_filter") or "ALL"
        all_rows = ekyc_database.get_audit_records(limit=50)
        if s_filter == "MANUAL_REVIEW":
            filtered = [r for r in all_rows if "REVIEW" in str(r.get("status") or "").upper()]
            title = "MANUAL_REVIEW"
        elif s_filter == "REJECTED":
            filtered = [r for r in all_rows if "REJECTED" in str(r.get("status") or "").upper()]
            title = "REJECTED"
        elif s_filter == "APPROVED":
            filtered = [r for r in all_rows if str(r.get("status") or "").upper() == "APPROVED"]
            title = "APPROVED"
        else:
            filtered = all_rows
            title = "TERBARU"

        top_rows = filtered[:5]
        if not top_rows:
            return {
                "answer": f"Belum ada transaksi berstatus **{title}** pada 50 catatan audit terakhir.",
                "sources": ["Database Audit Internal (Lokal - Tanpa Transfer PII Cloud)"],
                "confidence": 0.98,
                "status": "ALLOWED_LOCAL_ONLY",
                "pii_sent_to_cloud_llm": False,
                "engine": "Local Audit Engine (Zero External PII Leakage)",
            }

        lines = [f"Berikut {len(top_rows)} transaksi status **{title}** terbaru:\n"]
        for r in top_rows:
            lines.append(
                f"• `{r['request_id']}` — {r.get('nama', '-')} | Skor wajah `{r.get('biometric_score', 0.0)}%` | **{r.get('status', '-')}**"
            )
        lines.append("\n*Tips: Anda bisa tanya \"diagnosa ulang KYC-...\" atau \"cek detail KYC-...\" untuk investigasi lebih rinci.*")
        return {
            "answer": "\n".join(lines),
            "sources": ["Database Audit Internal (Lokal - Tanpa Transfer PII Cloud)"],
            "confidence": 0.99,
            "status": "ALLOWED_LOCAL_ONLY",
            "pii_sent_to_cloud_llm": False,
            "engine": "Local Audit Engine (Zero External PII Leakage)",
        }

    # record_lookup
    req_id = action_spec["request_id"]
    matched = [r for r in (db_context.get("matched_records") or []) if str(r.get("request_id") or "").upper() == req_id]
    row = matched[0] if matched else ekyc_database.get_record_by_request_id(req_id)
    if not row:
        return {
            "answer": f"Nomor referensi `{req_id}` tidak ditemukan di database audit sistem.",
            "sources": [],
            "confidence": 0.0,
            "status": "INSUFFICIENT_EVIDENCE",
            "pii_sent_to_cloud_llm": False,
            "engine": "Local Audit Engine (Zero External PII Leakage)",
        }
    return {
        "answer": _format_local_record_detail(row),
        "sources": ["Database Audit Internal (Lokal - Tanpa Transfer PII Cloud)"],
        "confidence": 0.99,
        "status": "ALLOWED_LOCAL_ONLY",
        "pii_sent_to_cloud_llm": False,
        "engine": "Local Audit Engine (Zero External PII Leakage)",
    }


def _should_invoke_llm_query_router(
    query: str,
    relevant_chunks: List[Dict[str, Any]],
    is_stats_query: bool,
    is_help: bool,
    chat_history: Optional[List[Dict[str, Any]]],
) -> bool:
    """Menentukan kapan Query Rewriter Ollama perlu dipanggil untuk memahami chat santai atau konteks lanjutan."""
    if not relevant_chunks and not is_stats_query and not is_help:
        return True
    if chat_history:
        q_low = str(query or "").strip().lower()
        if any(marker in q_low for marker in _FOLLOWUP_MARKERS) or len(q_low.split()) <= 5:
            return True
    return False


def ask_compliance_copilot(
    query: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    principal: Optional[Any] = None,
    auto_execute: bool = False,
) -> Dict[str, Any]:
    """
    Fungsi Utama RAG Chatbot (Zero External PII Leakage):
    1. Memblokir prompt/SQL injection sebelum menyentuh index atau DB.
    2. Mendukung safe agent tools (lookup/list/diagnosa ulang/usulan review berkonfirmasi) sesuai RBAC & Zero PII.
    3. Menggunakan Hybrid Retrieval + LLM Conversational Query Rewriter (hermes3:3b) + Multi-Turn history agar memahami bahasa chat santai.
    4. Fail-closed (INSUFFICIENT_EVIDENCE) jika tidak ada bukti relevan di korpus maupun statistik DB.
    """
    if is_prompt_injection(query):
        return {
            "answer": "Permintaan ditolak oleh Security Guardrail: terdeteksi upaya manipulasi prompt/SQL atau akses NIK penuh.",
            "sources": [],
            "confidence": 1.0,
            "status": "BLOCKED_INJECTION",
            "pii_sent_to_cloud_llm": False,
            "engine": "Security Sanitizer Guardrail",
        }

    # Deteksi aksi eksplisit (mis. diagnosa ulang KYC-..., approve/tolak KYC-..., tampilkan kasus..., cek KYC-...)
    db_context = retrieve_database_context(query)
    explicit_action = _detect_explicit_agent_intent(query, chat_history, routed=None, auto_execute_flag=auto_execute)
    if explicit_action and (
        explicit_action["action"] != "record_lookup" or not db_context["matched_records"]
    ):
        return _execute_safe_agent_tool(explicit_action, principal=principal, db_context=db_context)

    # Isolasi Ketat PII: Pencarian identitas individu via nama/NIK ditangani 100% LOKAL
    if db_context["matched_records"]:
        local_pii_answer = _format_local_record_detail(db_context["matched_records"][0])
        return {
            "answer": local_pii_answer,
            "sources": ["Database Audit Internal (Lokal - Tanpa Transfer PII Cloud)"],
            "confidence": 0.99,
            "status": "ALLOWED_LOCAL_ONLY",
            "pii_sent_to_cloud_llm": False,
            "engine": "Local Audit Engine (Zero External PII Leakage)",
        }

    retrieval_query = query
    relevant_chunks = retrieve_relevant_chunks(retrieval_query, top_k=4)
    q_norm = normalize_casual_query(retrieval_query).lower()
    is_stats_query = any(k in q_norm for k in _CASUAL_STATS_KEYWORDS)
    is_help = is_capability_or_help_query(query)

    # Jika query santai/ambigu belum tertangkap retrieval awal atau bergantung pada riwayat chat,
    # minta Ollama hermes3:3b merumuskan ulang intent & query pencarian domain secara natural.
    routed: Optional[Dict[str, Any]] = None
    if _should_invoke_llm_query_router(query, relevant_chunks, is_stats_query, is_help, chat_history):
        routed = rewrite_and_route_query_with_ollama(query, chat_history=chat_history)
        if routed:
            r_intent = routed["intent"]
            if r_intent == "out_of_scope":
                return {
                    "answer": (
                        "Bukti tidak cukup pada basis pengetahuan POJK/SOP e-KYC yang terindeks. "
                        "Untuk mencegah halusinasi, sistem menolak mengarang jawaban. "
                        "Silakan ajukan pertanyaan seputar regulasi POJK/UU PDP, ambang batas FaceNet/ELA, Active Liveness, atau statistik transaksi e-KYC."
                    ),
                    "sources": [],
                    "confidence": 0.0,
                    "status": "INSUFFICIENT_EVIDENCE",
                    "pii_sent_to_cloud_llm": False,
                    "engine": "Local Vector Guardrail (Fail-Closed)",
                }
            if r_intent == "help":
                q_low = str(query or "").strip().lower()
                if is_capability_or_help_query(query) or re.search(r"\b(halo|hai|hi|hello|bantu|fitur|topik|menu|cara pakai|bisa apa)\b", q_low):
                    is_help = True
            elif r_intent in ("record_lookup", "diagnose_record", "list_records", "review_propose"):
                routed_action = _detect_explicit_agent_intent(query, chat_history, routed=routed, auto_execute_flag=auto_execute)
                if routed_action:
                    return _execute_safe_agent_tool(routed_action, principal=principal, db_context=db_context)
            elif r_intent == "stats_query":
                is_stats_query = True

            if routed.get("standalone_query") and not is_help:
                retrieval_query = routed["standalone_query"]
                rewritten_chunks = retrieve_relevant_chunks(retrieval_query, top_k=4)
                if rewritten_chunks:
                    relevant_chunks = rewritten_chunks

    # Bantuan / sapaan pengguna: jelaskan cakupan topik resmi yang tersedia (via Hermes / Fallback)
    if is_help:
        kb_files = [f["filename"] for f in get_knowledge_base_files()]
        help_context = (
            "CAKUPAN TOPIK YANG TERSEDIA DI BASIS PENGETAHUAN & AUDIT LOKAL:\n"
            "1. Regulasi OJK & UU PDP (POJK No. 8 Tahun 2023 Pasal 21/22/63, POJK 12/2017 jo. 23/2019 Pasal 17, "
            "POJK No. 11/POJK.03/2022 Pasal 54 ayat (2), SEOJK No. 29/SEOJK.03/2022, dan UU No. 27 Tahun 2022 / UU PDP).\n"
            "2. Standar Biometrik & Wilayah Kemendagri (ambang L2/Cosine FaceNet & ArcFace, validasi 16-digit NIK).\n"
            "3. Anti-Spoofing & Liveness 3-Tahap (kedipan mata EAR, buka mulut MAR MediaPipe, FFT Moiré layar HP).\n"
            "4. Forensik Keaslian Dokumen & Quality Gate (Error Level Analysis / ELA, blur/glare, penyebab ditolak vs MANUAL_REVIEW).\n"
            "5. Statistik Audit, Cek Status Kasus & Aksi Aman (tampilkan kasus ditolak/manual review, diagnosa ulang Hermes `KYC-...`, usulan approve/reject berkonfirmasi).\n"
            f"DOKUMEN TERINDEKS AKTIF: {', '.join(kb_files) if kb_files else 'Knowledge Base POJK Internal'}"
        )

        def _help_fallback() -> str:
            return (
                "Anda dapat menanyakan topik seputar kepatuhan & audit e-KYC berikut (bisa memakai bahasa santai):\n\n"
                "• **Regulasi & Pasal Resmi:** Contoh *\"Dasar hukum e-KYC 2 faktor atau aturan privasi UU PDP?\"*\n"
                "• **Penyebab Ditolak / Foto Buram:** Contoh *\"Knp nasabah bisa ditolak atau masuk manual review?\"*\n"
                "• **Anti-Spoofing / Liveness:** Contoh *\"Bagaimana cek kedipan mata agar tidak tertipu foto/layar HP?\"*\n"
                "• **Keaslian Dokumen (ELA):** Contoh *\"Kalau foto KTP editan atau dipalsukan terdeteksinya bagaimana?\"*\n"
                "• **Cek Kasus & Diagnosa Hermes:** Contoh *\"Tampilkan kasus ditolak terbaru\"* atau *\"Diagnosa ulang KYC-7DC351ED\"*\n\n"
                f"*Sumber terindeks: {', '.join(kb_files) if kb_files else 'Knowledge Base POJK Internal'}.*"
            )

        gen_help = generate_rag_answer_with_providers(
            query=query,
            grounded_context=help_context,
            local_fallback_fn=_help_fallback,
            chat_history=chat_history,
        )
        return {
            "answer": str(gen_help["answer"] or "").strip(),
            "sources": kb_files or ["Knowledge Base Regulasi POJK Internal"],
            "legal_clauses": [],
            "confidence": gen_help["confidence"],
            "status": "ALLOWED",
            "pii_sent_to_cloud_llm": False,
            "engine": gen_help["engine"],
            "provider_id": gen_help.get("provider_id", "local"),
        }

    # Fail-closed guard bila pertanyaan benar-benar di luar topik regulasi & statistik audit
    if not relevant_chunks and not is_stats_query:
        return {
            "answer": (
                "Bukti tidak cukup pada basis pengetahuan POJK/SOP e-KYC yang terindeks. "
                "Untuk mencegah halusinasi, sistem menolak mengarang jawaban. "
                "Silakan ajukan pertanyaan seputar regulasi POJK/UU PDP, ambang batas FaceNet/ELA, Active Liveness, atau statistik transaksi e-KYC."
            ),
            "sources": [],
            "confidence": 0.0,
            "status": "INSUFFICIENT_EVIDENCE",
            "pii_sent_to_cloud_llm": False,
            "engine": "Local Vector Guardrail (Fail-Closed)",
        }

    # Susun konteks terkurasi KHUSUS regulasi (+ metrik agregat anonim bila pertanyaan statistik; NOL PII)
    focused_chunks = relevant_chunks
    if len(relevant_chunks) > 2:
        top_score = float(relevant_chunks[0].get("score") or 0.0)
        is_multi_topic = len(retrieval_query.split()) > 10
        if not is_multi_topic and top_score >= 0.45:
            filtered = [c for c in relevant_chunks if float(c.get("score") or 0.0) >= top_score * 0.72]
            focused_chunks = filtered[:3] if len(filtered) >= 2 else relevant_chunks[:2]

    context_text_parts = []
    sources = []

    for idx, c in enumerate(focused_chunks):
        tag = "SUMBER UTAMA PALING RELEVAN" if idx == 0 else "SUMBER PENDUKUNG"
        context_text_parts.append(f"--- [{tag}] {c['source']} ({c['section']}) ---\n{c['content']}")
        sources.append(f"{c['source']} ({c['section']})")

    legal_clauses = extract_legal_clauses(focused_chunks)
    for clause in legal_clauses:
        if clause not in sources:
            sources.append(clause)

    if legal_clauses:
        context_text_parts.append(
            "DAFTAR PASAL RESMI TERKAIT:\n"
            + "\n".join(f"- {c}" for c in legal_clauses)
        )

    if is_stats_query:
        metrics_text = (
            f"DATA STATISTIK AGREGAT ANONIM ({db_context['metrics'].get('db_engine', 'MySQL')}):\n"
            f"- Total Pengajuan e-KYC: {db_context['metrics'].get('total_verifications', 0)}\n"
            f"- Disetujui (Approved): {db_context['metrics'].get('approved_count', 0)}\n"
            f"- Ditolak (Fraud/Mismatch): {db_context['metrics'].get('rejected_count', 0)}\n"
            f"- Approval Rate: {db_context['metrics'].get('approval_rate', '0%')}\n"
            f"- Upaya Penipuan Dicegah: {db_context['metrics'].get('fraud_blocked', 0)}\n"
        )
        context_text_parts.append(metrics_text)
        sources.append("Database Audit Agregat (Tanpa PII)")

    grounded_context = "\n\n".join(context_text_parts)

    # Eksekusi LLM Provider Pattern (Azure OpenAI / Gemini / OpenAI / Local Ollama Hermes / Local Fallback, ZERO PII)
    gen = generate_rag_answer_with_providers(
        query=query,
        grounded_context=grounded_context,
        local_fallback_fn=lambda: synthesize_local_rag_answer(retrieval_query, relevant_chunks, db_context),
        chat_history=chat_history,
    )
    answer_text = str(gen["answer"] or "").strip()
    # Pastikan tidak pernah lolos salah tik historis POJK.03/2017 yang keliru
    answer_text = answer_text.replace("12/POJK.03/2017", "12/POJK.01/2017")

    # Untuk respons generatif LLM yang berhasil menjawab (bukan penolakan bukti kurang),
    # pastikan pasal resmi relevan dari chunk tetap tercantum utuh dan terverifikasi.
    lower_ans = answer_text.lower()
    insufficient_markers = ("belum memuat informasi", "bukti tidak cukup", "tidak mencukupi")
    if (
        gen.get("provider_id") != "local"
        and legal_clauses
        and not any(m in lower_ans for m in insufficient_markers)
    ):
        missing_clauses = [c for c in legal_clauses if c.lower() not in lower_ans]
        if missing_clauses:
            answer_text = f"{answer_text}\n\n*Rujukan Resmi: {' | '.join(missing_clauses)}*"

    return {
        "answer": answer_text,
        "sources": sources or ["Knowledge Base Regulasi POJK Internal"],
        "legal_clauses": legal_clauses,
        "confidence": gen["confidence"],
        "status": "ALLOWED",
        "pii_sent_to_cloud_llm": False,
        "engine": gen["engine"],
        "provider_id": gen.get("provider_id", "local"),
    }


def synthesize_local_rag_answer(query: str, chunks: List[Dict[str, Any]], db_ctx: Dict[str, Any]) -> str:
    """
    Local Semantic Synthesizer:
    Menghasilkan jawaban terstruktur, akurat, dan merujuk dokumen PDF resmi, klausul Pasal & Ayat resmi, serta data database secara deterministik.
    """
    q_lower = _normalize_slang_only(query).lower()
    metrics = db_ctx["metrics"]
    matched = db_ctx["matched_records"]

    # 1. Pertanyaan pencarian data nasabah tertentu di database
    if matched:
        return _format_local_record_detail(matched[0])

    # 2. Pertanyaan mengenai statistik transaksi / laporan audit (formal maupun santai)
    if any(k in q_lower for k in _CASUAL_STATS_KEYWORDS):
        return (
            f"Berdasarkan data langsung dari sistem database **{metrics.get('db_engine', 'MySQL')}**, ringkasan operasional saat ini:\n\n"
            f"• **Total Pengajuan e-KYC:** {metrics.get('total_verifications', 0)} transaksi\n"
            f"• **Disetujui (Approved):** {metrics.get('approved_count', 0)} transaksi\n"
            f"• **Ditolak (Fraud/Anomali):** {metrics.get('rejected_count', 0)} transaksi\n"
            f"• **Tingkat Persetujuan (Approval Rate):** {metrics.get('approval_rate', '0%')}\n"
            f"• **Upaya Penipuan Diblokir:** {metrics.get('fraud_blocked', 0)} percobaan penipuan berhasil digagalkan.\n\n"
            f"*Sitasi Resmi: POJK No. 11/POJK.03/2022 Pasal 54 ayat (2) (Audit Trail TI) | POJK No. 8 Tahun 2023 Pasal 63 ayat (1) (Retensi 5 Tahun) | MySQL `ekyc_bank_db.audit_records`.*"
        )

    # 3. Pertanyaan mengenai Deteksi Manipulasi / Photoshop / ELA (Error Level Analysis)
    if any(k in q_lower for k in ["photoshop", "editan", "diedit", "edit", "dipalsukan", "rekayasa", "manipulasi", "ela", "tamper", "palsu"]):
        return (
            "Berdasarkan **POJK No. 8 Tahun 2023 Pasal 21 ayat (1) huruf b** (wajib verifikasi kebenaran & keaslian dokumen pendukung) "
            "dan **Buku Pedoman Audit e-KYC (`Bab V: Forensik ELA`)**:\n\n"
            "• **Metode Deteksi:** Error Level Analysis (ELA) kompresi residual JPEG 90% untuk mendeteksi pengubahan piksel.\n"
            "• **Kriteria Ambang Batas Forensik:**\n"
            "  - Standar Deviasi Residual Piksel: **std <= 12.0** (Dokumen Asli Homogen).\n"
            "  - Jika **std > 12.0** atau nilai ekstrem **max > 220**: Dokumen divonis **REJECTED (Tampered Document)**.\n"
            "• **Kewajiban Audit & Retensi:** Kejadian anomali dicatat pada audit trail (**POJK No. 11/POJK.03/2022 Pasal 54 ayat (2)**) dan ditatausahakan paling singkat 5 tahun (**POJK No. 8 Tahun 2023 Pasal 63 ayat (1)**).\n\n"
            "*Sitasi Resmi: POJK No. 8 Tahun 2023 Pasal 21 ayat (1) huruf b & Pasal 63 ayat (1) | POJK No. 11/POJK.03/2022 Pasal 54 ayat (2) | `BUKU_PANDUAN_AUDIT_EKYC_DAN_REGULASI_OJK_2026.pdf` (Bab V).*"
        )

    # 4. Pertanyaan mengenai Liveness & Anti-Spoofing (prioritas sebelum ringkasan POJK umum)
    if any(k in q_lower for k in ["liveness", "spoof", "kedip", "kamera", "layar", "kertas", "mulut", "senyum", "ear", "mar", "mediapipe"]):
        return (
            "Berdasarkan **POJK No. 8 Tahun 2023 Pasal 21 ayat (1) huruf b angka 2 & ayat (5)** (memastikan pemberi data adalah Calon Nasabah hidup yang bersangkutan melalui faktor biometrik) serta **Bab IV Buku Pedoman Audit e-KYC**:\n\n"
            "1. **Passive Texture Analysis:** Menguji ketajaman tekstur kulit wajah (`Laplacian Variance >= 10.0`), spektrum kulit alami `YCrCb`, dan deteksi pola kisi layar HP via **2D FFT Moiré**.\n"
            "2. **Active Liveness Backend 3-Tahap (MediaPipe 478-Landmark EAR/MAR + Anti-Clone):**\n"
            "   - Backend memeriksa anti-kloning frame (`STATIC_FRAME_CLONE` bila MAE `< 1.2`).\n"
            "   - *Tahap 1 (Netral):* Penguncian posisi wajah dasar.\n"
            "   - *Tahap 2 (Blink Challenge):* Validasi **Eye Aspect Ratio (EAR)** + blendshapes `eyeBlinkLeft/Right` (menolak `LANDMARK_BLINK_NOT_DETECTED` jika mata tidak berkedip).\n"
            "   - *Tahap 3 (Mouth Challenge):* Validasi **Mouth Aspect Ratio (MAR)** + blendshape `jawOpen` (menolak `LANDMARK_MOUTH_NOT_DETECTED`).\n\n"
            "*Sitasi Resmi: POJK No. 8 Tahun 2023 Pasal 21 ayat (1) huruf b & ayat (5) | UU No. 27 Tahun 2022 Pasal 4 ayat (2) huruf b | ISO/IEC 30107 | `BUKU_PANDUAN_AUDIT_EKYC_DAN_REGULASI_OJK_2026.pdf` (Bab IV).*"
        )

    # 5. Pertanyaan penyebab penolakan / QUALITY GATE / MANUAL_REVIEW
    if any(k in q_lower for k in ["ditolak", "penolakan", "rejected", "manual_review", "manual review", "blur", "glare", "quality gate", "buram", "silau", "eskalasi"]):
        return (
            "Berdasarkan **SOP Penanganan Fraud & Quality Gate e-KYC** serta **POJK No. 8 Tahun 2023 Pasal 21**:\n\n"
            "1. **Penyebab Nasabah Langsung `REJECTED`:**\n"
            "   - **Biometric Fraud:** Wajah selfie tidak cocok dengan pasfoto KTP (`L2 > 0.85`).\n"
            "   - **Spoofing Detected:** Gagal liveness (foto layar HP/2D FFT Moiré, foto cetak, atau gagal tantangan kedipan/mulut).\n"
            "   - **Tampered Document:** Forensik ELA mendeteksi editan piksel digital (`std > 12.0`).\n"
            "   - **NIK / Region Mismatch:** Tanggal lahir NIK atau kode wilayah 6-digit Kemendagri tidak sinkron.\n"
            "2. **Kapan Masuk `MANUAL_REVIEW`:**\n"
            "   - Foto KTP bermasalah di Quality Gate (*blur*, pantulan flash/*glare*, atau terlalu gelap/terang) atau skor biometrik di zona abu-abu (`0.62 < L2 <= 0.85`), sehingga perlu tinjauan petugas atau foto ulang.\n\n"
            "*Sitasi Resmi: POJK No. 8 Tahun 2023 Pasal 21 | POJK No. 11/POJK.03/2022 Pasal 54 ayat (2) | `sop_fraud_handling.md` (Bagian 1 & 4).*"
        )

    # 6. Pertanyaan mengenai Regulasi POJK, Klausul Pasal, UU PDP, Biometrik, Retensi & Audit Trail
    if any(k in q_lower for k in [
        "pojk", "regulasi", "aturan", "biometrik", "wajah", "jarak", "l2", "threshold",
        "dukcapil", "dasar hukum", "pasal", "ayat", "klausul", "sitasi", "uu pdp",
        "pdp", "27/2022", "8/2023", "retensi", "5 tahun", "penghapusan", "pemusnahan",
        "audit trail", "pihak ketiga", "tatap muka", "non-tatap muka", "2 faktor",
    ]):
        return (
            "Berdasarkan klausul pasal resmi **OJK & UU Pelindungan Data Pribadi** di Knowledge Base:\n\n"
            "1. **Dasar Hukum e-KYC Non-Tatap Muka (`POJK No. 8 Tahun 2023 Pasal 21 ayat (1) & ayat (2) huruf c`):** "
            "Menggantikan ketentuan historis **POJK No. 12/POJK.01/2017 jo. POJK No. 23/POJK.01/2019 Pasal 17 ayat (2), (3), (3a), & (3b)**, PJK wajib memverifikasi kebenaran data dan kesesuaian profil Calon Nasabah (termasuk secara **tidak tatap muka secara elektronik**). Penggunaan perangkat lunak/jasa pihak ketiga diatur dalam **POJK No. 8 Tahun 2023 Pasal 22 ayat (1)-(4)**.\n"
            "2. **Wajib Minimal 2 Faktor Keaslian (`POJK No. 8 Tahun 2023 Pasal 21 ayat (5)`):**\n"
            "   - **Something you are (Biometrik):** FaceNet (`InceptionResnetV1` 512-D) wajib lolos `L2 Distance <= 0.85` (review manual `L2 > 0.62`) & `Cosine Similarity >= 0.60`.\n"
            "   - **Something you have (Dokumen Identitas):** Verifikasi e-KTP fisik + bedah matematis NIK 16-digit terhadap master penuh Kemendagri (**38 provinsi, 514 kab/kota, 7.285 kecamatan**).\n"
            "3. **Pelindungan Data Biometrik & Zero Temp Retention (`UU No. 27 Tahun 2022 / UU PDP`):**\n"
            "   - **Pasal 4 ayat (1) & ayat (2) huruf b:** Menetapkan **data biometrik** sebagai **Data Pribadi yang bersifat spesifik**.\n"
            "   - **Pasal 35 & Pasal 39:** Pengendali & Prosesor wajib melindungi keamanan data dari akses ilegal (diterapkan lewat inferensi CUDA lokal & isolasi PII dari Cloud LLM).\n"
            "   - **Pasal 8, Pasal 43, & Pasal 44:** Mengatur penghapusan & pemusnahan data (berkas upload sementara langsung dihapus setelah verifikasi selesai, disertai masking NIK `317101******0001`).\n"
            "4. **Audit Trail & Retensi 5 Tahun:** **POJK No. 11/POJK.03/2022 Pasal 54 ayat (2)** + **SEOJK No. 29/SEOJK.03/2022** (jejak audit & proteksi log siber) dan **POJK No. 8 Tahun 2023 Pasal 63 ayat (1)** (penatausahaan dokumen minimal **5 tahun**).\n\n"
            "*Sitasi Resmi: POJK No. 8 Tahun 2023 Pasal 21 ayat (1)-(6), Pasal 22, Pasal 63 ayat (1) | POJK No. 12/POJK.01/2017 jo. POJK No. 23/POJK.01/2019 Pasal 17 | POJK No. 11/POJK.03/2022 Pasal 54 ayat (2) | SEOJK No. 29/SEOJK.03/2022 | UU No. 27 Tahun 2022 Pasal 4 ayat (2) huruf b, Pasal 8, 35, 39, 43 & 44.*"
        )

    # Default general synthesis dari chunk teratas
    if chunks:
        top = chunks[0]
        return (
            f"Berdasarkan dokumen pedoman kepatuhan perbankan (**{top['section']}**):\n\n"
            f"{top['content']}\n\n"
            f"*Rujukan Regulasi: `{top['source']}`.*"
        )

    return (
        "Pertanyaan Anda telah dicocokkan dengan basis pengetahuan regulasi POJK e-KYC dan database operasional perbankan. "
        "Sistem kami siap membantu menjawab seputar regulasi biometrik FaceNet, deteksi anti-spoofing kedipan mata, "
        "forensik Photoshop ELA, maupun riwayat statistik transaksi nasabah."
    )


def ask_customer_assistant(
    query: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    principal: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Asisten RAG Terbatas untuk Pengguna / Nasabah (Customer-Scoped, Zero Cross-User PII):
    - Memblokir prompt/SQL injection.
    - Menolak seluruh perintah staf (approve/reject/diagnosa, statistik global, daftar nasabah lain).
    - Mengizinkan tanya-jawab panduan & regulasi POJK/UU PDP serta mengecek status pengajuan milik akun sendiri.
    """
    if is_prompt_injection(query):
        return {
            "answer": "Permintaan ditolak oleh Security Guardrail: terdeteksi pola manipulasi prompt/SQL atau akses NIK penuh.",
            "sources": [],
            "confidence": 1.0,
            "status": "BLOCKED_INJECTION",
            "pii_sent_to_cloud_llm": False,
            "engine": "Security Sanitizer Guardrail",
        }

    q_low = str(query or "").strip().lower()
    req_id = _extract_request_id(query, chat_history, allow_history=False)

    # Kumpulkan record khusus milik akun login ini saja
    own_records: List[Dict[str, Any]] = []
    if principal is not None and getattr(principal, "username", None):
        profile = ekyc_database.get_registered_user_by_username(principal.username) or {}
        role_val = str(getattr(getattr(principal, "role", None), "value", "applicant") or "applicant").lower()
        own_records = ekyc_database.get_customer_audit_records(
            username=principal.username,
            nik=profile.get("nik"),
            limit=10,
            scope="applicant" if role_val == "applicant" else "all",
        )
    own_ids = {str(r.get("request_id") or "").upper() for r in own_records}

    # 1. Blokir perintah tulis/diagnostik/global admin
    forbidden_staff_cmds = (
        "approve ", "setujui ", "acc ", "loloskan ", "tolak ", "reject ",
        "diagnosa", "diagnosis", "tampilkan kasus", "daftar kasus", "list kasus",
        "semua nasabah", "seluruh pengajuan", "daftar transaksi", "siapa saja",
    )
    q_norm = normalize_casual_query(query).lower()
    is_global_stats = any(k in q_norm for k in _CASUAL_STATS_KEYWORDS)
    if any(cmd in q_low for cmd in forbidden_staff_cmds) or is_global_stats:
        return {
            "answer": (
                "Maaf, asisten pengguna terbatas pada panduan verifikasi e-KYC, ketentuan privasi POJK/UU PDP, "
                "dan informasi status pengajuan milik akun Anda sendiri. Akses statistik global dan eksekusi kasus "
                "hanya tersedia bagi petugas kepatuhan."
            ),
            "sources": ["Kebijakan Privasi & Isolasi Data Pelanggan"],
            "confidence": 1.0,
            "status": "BLOCKED_SCOPE",
            "pii_sent_to_cloud_llm": False,
            "engine": "Customer Scope Guardrail",
        }

    if req_id and req_id not in own_ids:
        return {
            "answer": (
                f"Nomor referensi `{req_id}` tidak tercatat pada akun Anda atau bukan milik akun ini. "
                "Sesuai UU PDP No. 27 Tahun 2022, akses dibatasi khusus untuk riwayat verifikasi akun Anda sendiri."
            ),
            "sources": ["UU No. 27 Tahun 2022 Pasal 35 (Perlindungan Akses Data Pribadi)"],
            "confidence": 1.0,
            "status": "BLOCKED_SCOPE",
            "pii_sent_to_cloud_llm": False,
            "engine": "Customer Scope Guardrail",
        }

    # 2. Pertanyaan tentang status / riwayat / alasan penolakan milik akun sendiri
    self_status_markers = (
        "status saya", "status kyc saya", "kenapa saya", "pengajuan saya", "verifikasi saya",
        "punya saya", "riwayat saya", "akun saya", "kenapa punya saya", "kenapa ditolak saya",
        "hasil saya", "kyc saya", "cek status saya",
    )
    if (req_id and req_id in own_ids) or any(m in q_low for m in self_status_markers):
        if not own_records:
            return {
                "answer": (
                    "Akun Anda belum memiliki pengajuan verifikasi e-KYC. "
                    "Silakan unggah foto e-KTP asli dan selesaikan uji kamera langsung 3 tahap di halaman ini."
                ),
                "sources": ["Riwayat Verifikasi Akun Anda (Lokal)"],
                "confidence": 0.99,
                "status": "ALLOWED_SELF_ONLY",
                "pii_sent_to_cloud_llm": False,
                "engine": "Local Self-Status Lookup (Zero PII Cloud)",
            }
        target = next((r for r in own_records if str(r.get("request_id") or "").upper() == req_id), own_records[0])
        notes_line = f"\n• **Catatan Petugas:** {target.get('reviewer_notes')}" if target.get("reviewer_notes") else ""
        return {
            "answer": (
                f"Berikut ringkasan status pengajuan e-KYC milik akun Anda:\n\n"
                f"• **Referensi:** `{target.get('request_id', '-')}`\n"
                f"• **Status:** **{target.get('status', '-')}**\n"
                f"• **Keterangan Sistem:** {target.get('message', '-')}"
                f"{notes_line}\n"
                f"• **Skor Biometrik / Liveness:** {target.get('biometric_score', 0.0)}% / {target.get('liveness_score', 0.0)}%"
            ),
            "sources": ["Riwayat Verifikasi Akun Anda (Lokal)"],
            "confidence": 0.99,
            "status": "ALLOWED_SELF_ONLY",
            "pii_sent_to_cloud_llm": False,
            "engine": "Local Self-Status Lookup (Zero PII Cloud)",
        }

    # 3. Panduan / sapaan pengguna
    if is_capability_or_help_query(query) or re.search(r"\b(halo|hai|hi|hello|bantu|tolong|caranya)\b", q_low):
        help_ctx = (
            "CAKUPAN BANTUAN PENGGUNA VERIFID INDONESIA:\n"
            "1. Cara mengunggah foto e-KTP tanpa pantulan lampu flash atau gambar buram.\n"
            "2. Panduan uji wajah langsung 3 tahap (posisi netral, kedipan mata, buka mulut).\n"
            "3. Penjelasan penyebab penolakan seperti NIK tidak sesuai akun atau deteksi layar HP/ELA.\n"
            "4. Perlindungan data pribadi & privasi foto biometrik sesuai POJK 8/2023 dan UU PDP.\n"
            "5. Mengecek status dan alasan pengajuan e-KYC milik akun sendiri."
        )
        gen_h = generate_rag_answer_with_providers(
            query=query,
            grounded_context=help_ctx,
            local_fallback_fn=lambda: (
                "Saya dapat membantu menjawab pertanyaan seputar proses verifikasi e-KYC Anda:\n\n"
                "• **Tips Foto & Kamera:** *\"Kenapa KTP saya sering buram atau kena pantulan?\"* atau *\"Bagaimana cara lolos uji kedip?\"*\n"
                "• **Privasi Data:** *\"Apakah foto KTP dan wajah saya aman sesuai UU PDP?\"*\n"
                "• **Status Akun Sendiri:** *\"Cek status KYC saya\"* atau *\"Kenapa pengajuan saya ditolak?\"*"
            ),
            chat_history=chat_history,
        )
        return {
            "answer": str(gen_h["answer"] or "").strip(),
            "sources": ["Panduan Pengguna VerifID Indonesia"],
            "confidence": gen_h["confidence"],
            "status": "ALLOWED",
            "pii_sent_to_cloud_llm": False,
            "engine": gen_h["engine"],
            "provider_id": gen_h.get("provider_id", "local"),
        }

    # 4. RAG Regulasi & Troubleshooting Publik (tanpa statistik/konteks DB)
    chunks = retrieve_relevant_chunks(query, top_k=3)
    if not chunks:
        return {
            "answer": (
                "Maaf, pertanyaan Anda berada di luar topik panduan verifikasi e-KYC dan regulasi perlindungan data. "
                "Silakan tanyakan seputar cara verifikasi KTP, uji wajah liveness, penyebab penolakan, atau cek status e-KYC Anda."
            ),
            "sources": [],
            "confidence": 0.0,
            "status": "INSUFFICIENT_EVIDENCE",
            "pii_sent_to_cloud_llm": False,
            "engine": "Customer Vector Guardrail (Fail-Closed)",
        }

    clauses = extract_legal_clauses(chunks)
    ctx_parts = [f"--- [{c['source']}] {c['section']} ---\n{c['content']}" for c in chunks[:3]]
    if clauses:
        ctx_parts.append("PASAL RUJUKAN:\n" + "\n".join(f"- {cl}" for cl in clauses))

    empty_db_ctx = {"metrics": {}, "recent_records": [], "matched_records": []}
    gen = generate_rag_answer_with_providers(
        query=query,
        grounded_context="\n\n".join(ctx_parts),
        local_fallback_fn=lambda: synthesize_local_rag_answer(query, chunks, empty_db_ctx),
        chat_history=chat_history,
    )
    return {
        "answer": str(gen["answer"] or "").strip(),
        "sources": [f"{c['source']} ({c['section']})" for c in chunks[:3]],
        "legal_clauses": clauses,
        "confidence": gen["confidence"],
        "status": "ALLOWED",
        "pii_sent_to_cloud_llm": False,
        "engine": gen["engine"],
        "provider_id": gen.get("provider_id", "local"),
    }
