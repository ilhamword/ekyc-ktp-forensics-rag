"""Bootstrap downloadable vision weights and rebuild the persistent FAISS compliance index."""

import pathlib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
LANDMARKER_PATH = MODELS_DIR / "face_landmarker.task"
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
ARCFACE_ONNX_PATH = MODELS_DIR / "arcface_w600k_r50.onnx"
ARCFACE_ONNX_URL = (
    "https://huggingface.co/maze/faceX/resolve/e010b5098c3685fd00b22dd2aec6f37320e3d850/w600k_r50.onnx"
)
ARCFACE_ONNX_FALLBACK_URL = (
    "https://huggingface.co/deepghs/insightface/resolve/4e1f33d3fe0e50a0945f3a53ab94ae8977ae7ddb/buffalo_s/w600k_mbf.onnx"
)


def download_face_landmarker() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if LANDMARKER_PATH.exists() and LANDMARKER_PATH.stat().st_size > 1_000_000:
        print(f"[OK] MediaPipe FaceLandmarker already present: {LANDMARKER_PATH}")
        return

    print(f"[Downloading] {LANDMARKER_URL} -> {LANDMARKER_PATH} ...")
    urllib.request.urlretrieve(LANDMARKER_URL, LANDMARKER_PATH)
    print(f"[OK] Saved {LANDMARKER_PATH} ({LANDMARKER_PATH.stat().st_size:,} bytes)")


def download_arcface_onnx() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if ARCFACE_ONNX_PATH.exists() and ARCFACE_ONNX_PATH.stat().st_size > 10_000_000:
        print(f"[OK] ArcFace ONNX already present: {ARCFACE_ONNX_PATH}")
        return

    for url in (ARCFACE_ONNX_URL, ARCFACE_ONNX_FALLBACK_URL):
        try:
            print(f"[Downloading] {url} -> {ARCFACE_ONNX_PATH} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "eKYC-Asset-Bootstrap/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(ARCFACE_ONNX_PATH, "wb") as out_f:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out_f.write(chunk)
            if ARCFACE_ONNX_PATH.exists() and ARCFACE_ONNX_PATH.stat().st_size > 10_000_000:
                print(f"[OK] Saved {ARCFACE_ONNX_PATH} ({ARCFACE_ONNX_PATH.stat().st_size:,} bytes)")
                return
        except Exception as exc:
            print(f"[WARN] Failed downloading from {url}: {exc}")
            if ARCFACE_ONNX_PATH.exists():
                ARCFACE_ONNX_PATH.unlink()
    raise RuntimeError("Failed to download ArcFace ONNX model weights.")


def build_faiss_index() -> None:
    import create_master_compliance_pdf  # noqa: F401
    import rag_knowledge_service

    rag_knowledge_service.load_and_chunk_knowledge_base()
    rag_knowledge_service._rebuild_vector_index(force_rebuild=True)
    print("[OK] Rebuilt persistent FAISS store in data/faiss_store/")


if __name__ == "__main__":
    download_face_landmarker()
    download_arcface_onnx()
    build_faiss_index()
