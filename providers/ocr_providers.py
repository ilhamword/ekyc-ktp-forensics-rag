"""OCR Provider Pattern implementations: Local EasyOCR CUDA (default) & Azure Document Intelligence."""

from __future__ import annotations

import os
import json
import time
import logging
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2

from providers.base import BaseOCRProvider

logger = logging.getLogger("eKYC-OCR-Providers")


class LocalEasyOCRCUDAProvider(BaseOCRProvider):
    """Provider OCR default 100% on-premise menggunakan EasyOCR (GPU CUDA / CPU)."""

    provider_id = "local_easyocr"
    display_name = "Local EasyOCR (CUDA/CPU On-Premise)"
    is_cloud = False

    def __init__(self, reader_factory: Callable[[], Any]) -> None:
        self._reader_factory = reader_factory

    def is_available(self) -> bool:
        return True

    def read_lines(self, image_input: Any) -> List[Tuple[Any, str, float]]:
        reader = self._reader_factory()
        return reader.readtext(image_input, detail=1)


class AzureDocumentIntelligenceOCRProvider(BaseOCRProvider):
    """
    Provider cadangan Azure AI Document Intelligence (prebuilt-read REST API).
    Dilindungi PII Gate: hanya aktif jika AZURE_DOC_INTEL_ALLOW_PII=true diset secara eksplisit
    demi kepatuhan UU PDP No. 27 Tahun 2022 & POJK No. 8 Tahun 2023 Pasal 22.
    """

    provider_id = "azure_doc_intel"
    display_name = "Azure AI Document Intelligence (Opt-In Cloud Fallback)"
    is_cloud = True

    def _cfg(self) -> Dict[str, Any]:
        return {
            "endpoint": (os.getenv("AZURE_DOC_INTEL_ENDPOINT") or "").strip().rstrip("/"),
            "api_key": (os.getenv("AZURE_DOC_INTEL_KEY") or "").strip(),
            "api_version": (os.getenv("AZURE_DOC_INTEL_API_VERSION") or "2024-11-30").strip(),
            "allow_pii": (os.getenv("AZURE_DOC_INTEL_ALLOW_PII") or "false").strip().lower() == "true",
        }

    def is_available(self) -> bool:
        c = self._cfg()
        return bool(c["endpoint"] and c["api_key"] and c["allow_pii"])

    def read_lines(self, image_input: Any) -> List[Tuple[Any, str, float]]:
        c = self._cfg()
        if not (c["endpoint"] and c["api_key"]):
            raise RuntimeError("Azure Document Intelligence credentials are not configured.")
        if not c["allow_pii"]:
            raise PermissionError(
                "Azure Document Intelligence diblokir oleh UU PDP Guardrail (set AZURE_DOC_INTEL_ALLOW_PII=true jika diizinkan)."
            )

        if isinstance(image_input, str):
            with open(image_input, "rb") as f:
                img_bytes = f.read()
        else:
            ok, encoded = cv2.imencode(".jpg", image_input, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                raise ValueError("Gagal mengencode citra ke JPEG untuk Azure Document Intelligence.")
            img_bytes = encoded.tobytes()

        analyze_url = (
            f"{c['endpoint']}/documentintelligence/documentModels/"
            f"prebuilt-read:analyze?api-version={c['api_version']}"
        )
        req = urllib.request.Request(
            analyze_url,
            data=img_bytes,
            headers={
                "Content-Type": "application/octet-stream",
                "Ocp-Apim-Subscription-Key": c["api_key"],
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            op_loc = resp.headers.get("Operation-Location") or resp.headers.get("operation-location")
            if not op_loc:
                payload = json.loads(resp.read().decode("utf-8"))
                return _parse_azure_lines(payload)

        # Poll Operation-Location hingga selesai (maks ~8 detik)
        for _ in range(16):
            poll_req = urllib.request.Request(
                op_loc,
                headers={"Ocp-Apim-Subscription-Key": c["api_key"]},
                method="GET",
            )
            with urllib.request.urlopen(poll_req, timeout=5.0) as poll_resp:
                result = json.loads(poll_resp.read().decode("utf-8"))
            status_val = str(result.get("status") or "").lower()
            if status_val == "succeeded":
                return _parse_azure_lines(result)
            if status_val == "failed":
                raise RuntimeError(f"Azure Document Intelligence failed: {result}")
            time.sleep(0.5)

        raise TimeoutError("Azure Document Intelligence polling timed out.")


def _parse_azure_lines(payload: Dict[str, Any]) -> List[Tuple[Any, str, float]]:
    """Mengonversi JSON response Azure Document Intelligence ke format EasyOCR (bbox, text, conf)."""
    analyze = payload.get("analyzeResult") or payload
    pages = analyze.get("pages") or []
    out: List[Tuple[Any, str, float]] = []
    for page in pages:
        for line in page.get("lines") or []:
            text = str(line.get("content") or "").strip()
            if not text:
                continue
            poly = line.get("polygon") or [0, 0, 100, 0, 100, 20, 0, 20]
            if len(poly) >= 8:
                bbox = [
                    [poly[0], poly[1]],
                    [poly[2], poly[3]],
                    [poly[4], poly[5]],
                    [poly[6], poly[7]],
                ]
            else:
                bbox = [[0, 0], [100, 0], [100, 20], [0, 20]]
            out.append((bbox, text, 0.99))
    return out


def resolve_ocr_provider(reader_factory: Callable[[], Any]) -> BaseOCRProvider:
    """
    Memilih provider OCR sesuai `OCR_PROVIDER`:
    - `local` (default): selalu LocalEasyOCRCUDAProvider (100% on-premise)
    - `azure_doc_intel` / `auto`: gunakan Azure Document Intelligence bila aktif & diizinkan, selain itu fallback lokal
    """
    mode = (os.getenv("OCR_PROVIDER") or "local").strip().lower()
    local = LocalEasyOCRCUDAProvider(reader_factory)
    if mode in ("azure_doc_intel", "auto"):
        azure = AzureDocumentIntelligenceOCRProvider()
        if azure.is_available():
            return azure
        if mode == "azure_doc_intel":
            logger.warning("OCR_PROVIDER=azure_doc_intel belum siap/diizinkan, fallback ke LocalEasyOCRCUDAProvider.")
    return local


def extract_ktp_lines_with_provider(
    reader_factory: Callable[[], Any],
    left_roi: Any,
    enhanced_gray: Any,
    deskewed_img: Any,
) -> Tuple[List[Tuple[Any, str, float]], str]:
    """Menjalankan OCR via provider aktif dan otomatis fallback ke EasyOCR lokal bila provider cloud gagal."""
    provider = resolve_ocr_provider(reader_factory)
    if provider.is_cloud:
        try:
            lines = provider.read_lines(deskewed_img)
            if len(lines) >= 3:
                return lines, provider.provider_id
        except Exception as exc:
            logger.warning("OCR provider '%s' gagal (%s), fallback ke EasyOCR lokal...", provider.provider_id, exc)
        provider = LocalEasyOCRCUDAProvider(reader_factory)

    results = provider.read_lines(left_roi)
    if len(results) < 4:
        results = provider.read_lines(enhanced_gray)
    if len(results) < 4:
        results = provider.read_lines(deskewed_img)
    return results, provider.provider_id
