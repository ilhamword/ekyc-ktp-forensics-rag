"""LLM Provider Pattern implementations: Azure OpenAI, Gemini, OpenAI, Local Ollama (Hermes), & Local Deterministic."""

from __future__ import annotations

import os
import re
import json
import logging
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from providers.base import BaseLLMProvider

logger = logging.getLogger("eKYC-LLM-Providers")


class AzureOpenAILLMProvider(BaseLLMProvider):
    """
    Provider Azure OpenAI (Azure AI Foundry / Cognitive Services) via REST API resmi.
    Hanya menerima chunk regulasi & statistik agregat (ZERO PII).
    """

    provider_id = "azure_openai"
    display_name = "Azure OpenAI (PII-Isolated Vector RAG)"
    is_cloud = True

    def _cfg(self) -> Dict[str, str]:
        return {
            "endpoint": (os.getenv("AZURE_OPENAI_ENDPOINT") or "").strip().rstrip("/"),
            "api_key": (os.getenv("AZURE_OPENAI_API_KEY") or "").strip(),
            "deployment": (os.getenv("AZURE_OPENAI_DEPLOYMENT") or "").strip(),
            "api_version": (os.getenv("AZURE_OPENAI_API_VERSION") or "2024-06-01").strip(),
        }

    def is_available(self) -> bool:
        c = self._cfg()
        return bool(c["endpoint"] and c["api_key"] and c["deployment"])

    def generate(
        self,
        query: str,
        grounded_context: str,
        local_fallback_fn: Optional[Callable[[], str]] = None,
    ) -> Optional[str]:
        c = self._cfg()
        if not (c["endpoint"] and c["api_key"] and c["deployment"]):
            return None

        url = (
            f"{c['endpoint']}/openai/deployments/{c['deployment']}"
            f"/chat/completions?api-version={c['api_version']}"
        )
        payload = {
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Anda adalah Asisten Kepatuhan AI e-KYC Perbankan. Jawab berdasarkan konteks RAG "
                        "dan wajib sertakan sitasi Pasal/Ayat resmi (POJK/UU PDP) tanpa mengarang."
                    ),
                },
                {"role": "user", "content": f"Konteks:\n{grounded_context}\n\nPertanyaan: {query}"},
            ],
            "temperature": 0.2,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "api-key": c["api_key"]},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choices = body.get("choices") or []
        if choices:
            content = ((choices[0].get("message") or {}).get("content") or "").strip()
            if content:
                return content
        return None


class GeminiLLMProvider(BaseLLMProvider):
    """Provider Google Gemini API (opsional, ZERO PII)."""

    provider_id = "gemini"
    display_name = "Google Gemini 1.5 Flash (PII-Isolated Vector RAG)"
    is_cloud = True

    def _api_key(self) -> str:
        return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()

    def is_available(self) -> bool:
        return bool(self._api_key())

    def generate(
        self,
        query: str,
        grounded_context: str,
        local_fallback_fn: Optional[Callable[[], str]] = None,
    ) -> Optional[str]:
        key = self._api_key()
        if not key:
            return None

        import google.generativeai as genai

        genai.configure(api_key=key)
        model = genai.GenerativeModel("gemini-1.5-flash")
        prompt = (
            "Anda adalah Asisten Kepatuhan AI & Lead Banking Auditor untuk sistem e-KYC perbankan.\n"
            "Jawab pertanyaan petugas bank dengan profesional, ringkas, tegas, dan berdasar HANYA pada konteks berikut.\n"
            "Wajib sertakan sitasi klausul Pasal & Ayat resmi (seperti POJK No. 8 Tahun 2023 Pasal 21/22/63, "
            "POJK No. 12/POJK.01/2017 jo. POJK No. 23/POJK.01/2019 Pasal 17, POJK No. 11/POJK.03/2022 Pasal 54 ayat (2), "
            "atau UU No. 27 Tahun 2022 Pasal 4/8/35/39/43-44) apabila ada di konteks, serta nama dokumen sumber.\n"
            "Jika tidak ada di konteks, nyatakan bahwa bukti dokumen tidak mencukupi.\n\n"
            f"KONTEKS TERVERIFIKASI (RAG KNOWLEDGE BASE & STATISTIK AGREGAT):\n{grounded_context}\n\n"
            f"PERTANYAAN PETUGAS: {query}\n\n"
            "JAWABAN AUDITOR:"
        )
        resp = model.generate_content(prompt)
        if resp and resp.text:
            return resp.text.strip()
        return None


class OpenAILLMProvider(BaseLLMProvider):
    """Provider OpenAI API (opsional, ZERO PII)."""

    provider_id = "openai"
    display_name = "OpenAI GPT-4o-mini (PII-Isolated Vector RAG)"
    is_cloud = True

    def _api_key(self) -> str:
        return (os.getenv("OPENAI_API_KEY") or "").strip()

    def is_available(self) -> bool:
        return bool(self._api_key())

    def generate(
        self,
        query: str,
        grounded_context: str,
        local_fallback_fn: Optional[Callable[[], str]] = None,
    ) -> Optional[str]:
        key = self._api_key()
        if not key:
            return None

        import openai

        client = openai.OpenAI(api_key=key)
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "Anda adalah Asisten Kepatuhan AI e-KYC Perbankan. Jawab berdasarkan konteks RAG dan wajib sertakan sitasi Pasal/Ayat resmi tanpa mengarang.",
                },
                {"role": "user", "content": f"Konteks:\n{grounded_context}\n\nPertanyaan: {query}"},
            ],
            temperature=0.2,
        )
        if resp.choices:
            return (resp.choices[0].message.content or "").strip()
        return None


_ALLOWED_ROUTER_INTENTS = {
    "knowledge_query",
    "stats_query",
    "record_lookup",
    "diagnose_record",
    "list_records",
    "review_propose",
    "help",
    "out_of_scope",
}


def _sanitize_chat_history(
    chat_history: Optional[List[Dict[str, Any]]],
    max_turns: int = 4,
    max_chars: int = 450,
) -> List[Dict[str, str]]:
    """Menyiapkan riwayat percakapan terakhir bebas-NIK untuk konteks multi-turn."""
    if not isinstance(chat_history, list):
        return []
    cleaned: List[Dict[str, str]] = []
    for item in chat_history[-max_turns:]:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        if role not in ("user", "assistant"):
            continue
        raw_content = str(item.get("content") or "").strip()
        if not raw_content:
            continue
        safe_content = re.sub(r"\b\d{16}\b", "[NIK_TERMASKING]", raw_content)[:max_chars]
        cleaned.append({"role": role, "content": safe_content})
    return cleaned


class LocalOllamaLLMProvider(BaseLLMProvider):
    """
    Provider Ollama lokal (Nous Hermes 3 / hermes3:3b) via POST /api/chat.
    Berjalan 100% di mesin lokal (Zero PII Cloud Leakage) dengan guardrail anti-halusinasi ketat.
    """

    provider_id = "ollama_hermes3"
    display_name = "Local Ollama (hermes3:3b RAG)"
    is_cloud = False

    def _cfg(self) -> Dict[str, Any]:
        try:
            num_gpu = int((os.getenv("OLLAMA_NUM_GPU") or "-1").strip())
        except ValueError:
            num_gpu = -1
        try:
            timeout_sec = max(1.0, float((os.getenv("OLLAMA_TIMEOUT_SECONDS") or "25.0").strip()))
        except ValueError:
            timeout_sec = 25.0
        return {
            "base_url": (os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").strip().rstrip("/"),
            "model": (os.getenv("OLLAMA_MODEL") or "hermes3:3b").strip(),
            "num_gpu": num_gpu,
            "timeout_sec": timeout_sec,
            "keep_alive": (os.getenv("OLLAMA_KEEP_ALIVE") or "2m").strip(),
        }

    def is_available(self) -> bool:
        c = self._cfg()
        return bool(c["base_url"] and c["model"])

    def generate(
        self,
        query: str,
        grounded_context: str,
        local_fallback_fn: Optional[Callable[[], str]] = None,
        chat_history: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[str]:
        c = self._cfg()
        if not (c["base_url"] and c["model"]):
            return None

        system_prompt = (
            "Anda adalah Staf Ahli Kepatuhan e-KYC Perbankan Indonesia yang ramah dan komunikatif.\n"
            "Jawab pertanyaan user secara langsung berdasarkan HANYA KONTEKS TERVERIFIKASI berikut "
            "(gunakan riwayat chat hanya untuk memahami konteks percakapan lanjutan):\n"
            "1. Gunakan bahasa Indonesia yang luwes, natural, komunikatif, tidak kaku, dan tetap sopan "
            "(langsung ke inti jawaban, jangan menyalin mentah seluruh teks dokumen).\n"
            "2. Utamakan penjelasan dari SUMBER UTAMA dan sebutkan istilah teknis serta angka ambang batas HANYA JIKA angka tersebut tertulis persis di konteks. "
            "Jika sebuah metrik tidak disertai angka ambang batas di konteks, JANGAN mengarang angka sendiri (jangan pernah mencampurkan metrik antar topik).\n"
            "3. Wajib sertakan nomor Pasal/Ayat atau sumber resmi yang relevan persis seperti tertera di konteks "
            "(misal: POJK No. 8 Tahun 2023 Pasal 21, POJK No. 12/POJK.01/2017 jo. POJK No. 23/POJK.01/2019 Pasal 17, "
            "POJK No. 11/POJK.03/2022 Pasal 54 ayat (2), atau UU No. 27 Tahun 2022 Pasal 4 ayat (2) huruf b).\n"
            "4. DILARANG KERAS mengarang aturan, angka tambahan, profesi, contoh pihak ketiga, atau fakta di luar teks konteks yang diberikan. "
            "Jika bukti di konteks tidak mencukupi untuk menjawab, tolak dengan sopan."
        )

        history_msgs = _sanitize_chat_history(chat_history)
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        messages.extend(history_msgs)
        messages.append(
            {
                "role": "user",
                "content": (
                    f"KONTEKS TERVERIFIKASI (REGULASI & STATISTIK AGREGAT):\n{grounded_context}\n\n"
                    f"PERTANYAAN PENGGUNA:\n{query}\n\n"
                    "JAWABAN RINGKAS, NATURAL & AKURAT:"
                ),
            }
        )

        payload = {
            "model": c["model"],
            "stream": False,
            "keep_alive": c["keep_alive"],
            "messages": messages,
            "options": {
                "temperature": 0.1,
                "num_gpu": c["num_gpu"],
                "num_ctx": 2048,
            },
        }
        req = urllib.request.Request(
            f"{c['base_url']}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=c["timeout_sec"]) as resp:
            raw_body = resp.read().decode("utf-8")

        parsed = json.loads(raw_body)
        content = ((parsed.get("message") or {}).get("content") or "").strip() if isinstance(parsed, dict) else ""
        return content or None

    def rewrite_and_route_query(
        self,
        query: str,
        chat_history: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Menerjemahkan bahasa chat bebas/santai & konteks lanjutan menjadi intent terstruktur
        dan query pencarian baku domain e-KYC/OJK via Ollama hermes3:3b JSON mode.
        """
        c = self._cfg()
        if not (c["base_url"] and c["model"]):
            return None

        router_system = (
            "Anda adalah Query Router untuk AI Audit & Kepatuhan e-KYC Perbankan Indonesia.\n"
            "Tugas Anda HANYA menerjemahkan pesan chat user (termasuk bahasa gaul/singkatan) dan riwayat chat menjadi JSON dengan tepat 6 key:\n"
            "- intent: salah satu dari [\"knowledge_query\", \"stats_query\", \"record_lookup\", \"diagnose_record\", \"list_records\", \"review_propose\", \"help\", \"out_of_scope\"]\n"
            "- standalone_query: kalimat pencarian lengkap berisi kata kunci domain e-KYC/OJK/SOP (kosong jika out_of_scope)\n"
            "- request_id: ID transaksi format KYC-XXXX jika disebut di pertanyaan atau riwayat chat (atau \"\")\n"
            "- status_filter: salah satu dari [\"MANUAL_REVIEW\", \"REJECTED\", \"APPROVED\", \"ALL\", \"\"]\n"
            "- review_decision: salah satu dari [\"APPROVED\", \"REJECTED\", \"\"] (khusus jika user menyuruh setujui/tolak kasus tertentu)\n"
            "- review_notes: catatan review singkat atau \"\"\n\n"
            "Panduan singkat:\n"
            "- Tanya aturan/penyebab ditolak/buram/silau/kedip/foto editan/privasi/retensi/pasal/manual review -> knowledge_query\n"
            "- Tanya jumlah/berapa lolos/total transaksi/approval rate -> stats_query\n"
            "- Tanya detail kasus KYC-XXXX atau nasabah tertentu -> record_lookup\n"
            "- Minta diagnosa ulang/analisis hermes kasus KYC-XXXX -> diagnose_record\n"
            "- Minta tampilkan daftar kasus manual review/rejected/approved -> list_records\n"
            "- Menyuruh approve/setujui/tolak kasus KYC-XXXX -> review_propose\n"
            "- HANYA untuk sapaan (halo/hai) atau tanya cara pakai/topik fitur chat ini -> help\n"
            "- Pertanyaan fakta umum di luar e-KYC/OJK/audit bank (contoh: siapa juara piala dunia, resep masak, cuaca, artis, hiburan) -> WAJIB out_of_scope (BUKAN help!)\n"
            "Keluarkan HANYA objek JSON valid."
        )

        history_msgs = _sanitize_chat_history(chat_history)
        user_payload = json.dumps(
            {
                "chat_history": history_msgs,
                "current_message": re.sub(r"\b\d{16}\b", "[NIK_TERMASKING]", str(query or "").strip()),
            },
            ensure_ascii=False,
        )
        payload = {
            "model": c["model"],
            "stream": False,
            "format": "json",
            "keep_alive": c["keep_alive"],
            "messages": [
                {"role": "system", "content": router_system},
                {"role": "user", "content": user_payload},
            ],
            "options": {
                "temperature": 0.0,
                "num_gpu": c["num_gpu"],
                "num_ctx": 2048,
                "num_predict": 160,
            },
        }
        req = urllib.request.Request(
            f"{c['base_url']}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=c["timeout_sec"]) as resp:
            raw_body = resp.read().decode("utf-8")

        outer = json.loads(raw_body)
        content = ((outer.get("message") or {}).get("content") or "").strip() if isinstance(outer, dict) else ""
        if not content:
            return None
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            return None

        intent = str(parsed.get("intent") or "").strip().lower()
        if intent not in _ALLOWED_ROUTER_INTENTS:
            return None

        req_id = str(parsed.get("request_id") or "").strip().upper()
        if req_id and not re.match(r"^KYC-[A-Z0-9]{4,}$", req_id):
            req_id = ""

        status_filter = str(parsed.get("status_filter") or "").strip().upper()
        if status_filter not in {"MANUAL_REVIEW", "REJECTED", "APPROVED", "ALL"}:
            status_filter = ""

        rev_dec = str(parsed.get("review_decision") or "").strip().upper()
        if rev_dec not in {"APPROVED", "REJECTED"}:
            rev_dec = ""

        return {
            "intent": intent,
            "standalone_query": str(parsed.get("standalone_query") or "").strip(),
            "request_id": req_id,
            "status_filter": status_filter,
            "review_decision": rev_dec,
            "review_notes": str(parsed.get("review_notes") or "").strip(),
        }


class LocalDeterministicLLMProvider(BaseLLMProvider):
    """Provider lokal deterministik (100% offline, zero hallucination, zero external calls)."""

    provider_id = "local"
    display_name = "Local Vector RAG Engine (Zero Hallucination)"
    is_cloud = False

    def is_available(self) -> bool:
        return True

    def generate(
        self,
        query: str,
        grounded_context: str,
        local_fallback_fn: Optional[Callable[[], str]] = None,
    ) -> Optional[str]:
        if local_fallback_fn is not None:
            return local_fallback_fn()
        return grounded_context


def resolve_llm_provider_chain() -> List[BaseLLMProvider]:
    """
    Menyusun urutan prioritas LLM Provider sesuai env `LLM_PROVIDER`:
    - `local`          : hanya LocalDeterministicLLMProvider
    - `ollama`         : LocalOllamaLLMProvider -> LocalDeterministic
    - `azure_openai`   : AzureOpenAILLMProvider -> LocalOllama -> LocalDeterministic
    - `gemini`         : GeminiLLMProvider -> LocalOllama -> LocalDeterministic
    - `openai`         : OpenAILLMProvider -> LocalOllama -> LocalDeterministic
    - `auto` (default) : AzureOpenAI -> Gemini -> OpenAI -> LocalOllama (hermes3:3b) -> LocalDeterministic
    """
    mode = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
    azure = AzureOpenAILLMProvider()
    gemini = GeminiLLMProvider()
    openai_p = OpenAILLMProvider()
    ollama = LocalOllamaLLMProvider()
    local = LocalDeterministicLLMProvider()

    mapping: Dict[str, List[BaseLLMProvider]] = {
        "local": [local],
        "ollama": [ollama, local],
        "ollama_hermes3": [ollama, local],
        "azure_openai": [azure, ollama, local],
        "gemini": [gemini, ollama, local],
        "openai": [openai_p, ollama, local],
        "auto": [azure, gemini, openai_p, ollama, local],
    }
    return mapping.get(mode, [azure, gemini, openai_p, ollama, local])


def is_ollama_in_llm_chain() -> bool:
    """Mengembalikan True bila LocalOllamaLLMProvider aktif di rantai provider saat ini."""
    return any(isinstance(p, LocalOllamaLLMProvider) and p.is_available() for p in resolve_llm_provider_chain())


def rewrite_and_route_query_with_ollama(
    query: str,
    chat_history: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Menjalankan query rewriter & intent router via Ollama secara aman dengan fallback None."""
    if not is_ollama_in_llm_chain():
        return None
    try:
        return LocalOllamaLLMProvider().rewrite_and_route_query(query=query, chat_history=chat_history)
    except Exception as exc:
        logger.debug("Query router Ollama dilewati (%s): %s", type(exc).__name__, exc)
        return None


def generate_rag_answer_with_providers(
    query: str,
    grounded_context: str,
    local_fallback_fn: Callable[[], str],
    chat_history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Menjalankan provider chain secara berurutan hingga memperoleh jawaban valid."""
    for provider in resolve_llm_provider_chain():
        if not provider.is_available():
            continue
        try:
            if isinstance(provider, LocalOllamaLLMProvider):
                text = provider.generate(
                    query=query,
                    grounded_context=grounded_context,
                    local_fallback_fn=local_fallback_fn,
                    chat_history=chat_history,
                )
            else:
                text = provider.generate(
                    query=query,
                    grounded_context=grounded_context,
                    local_fallback_fn=local_fallback_fn,
                )
            if text:
                return {
                    "answer": text,
                    "engine": provider.display_name,
                    "provider_id": provider.provider_id,
                    "confidence": 0.98 if provider.is_cloud else 0.95,
                }
        except Exception as exc:
            logger.warning("Provider LLM '%s' gagal (%s), beralih ke fallback berikutnya...", provider.provider_id, exc)

    return {
        "answer": local_fallback_fn(),
        "engine": LocalDeterministicLLMProvider.display_name,
        "provider_id": "local",
        "confidence": 0.95,
    }
