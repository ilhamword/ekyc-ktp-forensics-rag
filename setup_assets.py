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


def download_face_landmarker() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if LANDMARKER_PATH.exists() and LANDMARKER_PATH.stat().st_size > 1_000_000:
        print(f"[OK] MediaPipe FaceLandmarker already present: {LANDMARKER_PATH}")
        return

    print(f"[Downloading] {LANDMARKER_URL} -> {LANDMARKER_PATH} ...")
    urllib.request.urlretrieve(LANDMARKER_URL, LANDMARKER_PATH)
    print(f"[OK] Saved {LANDMARKER_PATH} ({LANDMARKER_PATH.stat().st_size:,} bytes)")


def build_faiss_index() -> None:
    import create_master_compliance_pdf  # noqa: F401
    import rag_knowledge_service

    rag_knowledge_service.load_and_chunk_knowledge_base()
    rag_knowledge_service._rebuild_vector_index(force_rebuild=True)
    print("[OK] Rebuilt persistent FAISS store in data/faiss_store/")


if __name__ == "__main__":
    download_face_landmarker()
    build_faiss_index()
