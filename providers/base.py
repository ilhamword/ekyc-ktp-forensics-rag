"""Abstract Provider interfaces & non-secret status registry for AI/ML backends."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple


class BaseLLMProvider(ABC):
    """Abstraksi penyedia LLM untuk Compliance RAG (wajib bebas PII untuk provider cloud)."""

    provider_id: str = "base"
    display_name: str = "Base LLM Provider"
    is_cloud: bool = False

    @abstractmethod
    def is_available(self) -> bool:
        """Mengembalikan True jika provider siap dipanggil."""

    @abstractmethod
    def generate(
        self,
        query: str,
        grounded_context: str,
        local_fallback_fn: Optional[Callable[[], str]] = None,
    ) -> Optional[str]:
        """Menghasilkan jawaban berbasis konteks RAG terverifikasi."""


class BaseOCRProvider(ABC):
    """Abstraksi penyedia OCR dokumen KTP yang mengembalikan format (bbox, text, confidence)."""

    provider_id: str = "base_ocr"
    display_name: str = "Base OCR Provider"
    is_cloud: bool = False

    @abstractmethod
    def is_available(self) -> bool:
        """Mengembalikan True jika provider siap memproses citra."""

    @abstractmethod
    def read_lines(self, image_input: Any) -> List[Tuple[Any, str, float]]:
        """Mengekstrak daftar (bbox_4pts, text, confidence) dari gambar KTP."""


def get_provider_registry_status() -> Dict[str, Any]:
    """Mengembalikan ringkasan status provider Auth, LLM, OCR, & Hermes tanpa membocorkan secret."""
    auth_mode = (os.getenv("AUTH_PROVIDER") or "hybrid").strip().lower()
    entra_ready = bool((os.getenv("AZURE_TENANT_ID") or "").strip() and (os.getenv("AZURE_CLIENT_ID") or "").strip())

    llm_mode = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
    azure_oai_ready = bool(
        (os.getenv("AZURE_OPENAI_ENDPOINT") or "").strip()
        and (os.getenv("AZURE_OPENAI_API_KEY") or "").strip()
        and (os.getenv("AZURE_OPENAI_DEPLOYMENT") or "").strip()
    )
    gemini_ready = bool((os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip())
    openai_ready = bool((os.getenv("OPENAI_API_KEY") or "").strip())

    ocr_mode = (os.getenv("OCR_PROVIDER") or "local").strip().lower()
    azure_doc_ready = bool(
        (os.getenv("AZURE_DOC_INTEL_ENDPOINT") or "").strip()
        and (os.getenv("AZURE_DOC_INTEL_KEY") or "").strip()
    )
    azure_doc_pii_opt_in = (os.getenv("AZURE_DOC_INTEL_ALLOW_PII") or "false").strip().lower() == "true"

    face_backend = (os.getenv("FACE_BACKEND") or "arcface_onnx").strip().lower()
    raw_onnx = (os.getenv("ARCFACE_ONNX_PATH") or "models/arcface_w600k_r50.onnx").strip()
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    onnx_path = raw_onnx if os.path.isabs(raw_onnx) else os.path.join(root_dir, raw_onnx)
    try:
        import onnxruntime  # noqa: F401
        ort_ready = True
    except Exception:
        ort_ready = False

    return {
        "auth": {
            "configured_mode": auth_mode,
            "local_rbac_active": auth_mode in ("local", "hybrid"),
            "entra_id_configured": entra_ready,
        },
        "llm": {
            "configured_mode": llm_mode,
            "azure_openai_configured": azure_oai_ready,
            "gemini_configured": gemini_ready,
            "openai_configured": openai_ready,
            "local_deterministic_ready": True,
        },
        "ocr": {
            "configured_mode": ocr_mode,
            "local_easyocr_cuda_default": True,
            "azure_doc_intel_configured": azure_doc_ready,
            "azure_doc_intel_pii_opt_in": azure_doc_pii_opt_in,
        },
        "biometric": {
            "configured_backend": face_backend,
            "arcface_onnx_present": os.path.exists(onnx_path),
            "onnxruntime_cpu_ready": ort_ready,
            "facenet_fallback_ready": True,
        },
        "hermes_agent": {
            "ollama_base_url": (os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").strip(),
            "ollama_model": (os.getenv("OLLAMA_MODEL") or "hermes3:3b").strip(),
            "ollama_num_gpu": (os.getenv("OLLAMA_NUM_GPU") or "-1").strip(),
            "ollama_keep_alive": (os.getenv("OLLAMA_KEEP_ALIVE") or "2m").strip(),
            "deterministic_fallback_ready": True,
        },
    }
