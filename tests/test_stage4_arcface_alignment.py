"""Stage 4 tests: 5-point MediaPipe landmark alignment & swappable ArcFace ONNX / FaceNet backend."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import ekyc_ktp_service


def _make_face_crop(variant: int = 0) -> np.ndarray:
    """Create a structured 200x200 synthetic face crop for ONNX/FaceNet inference tests."""
    img = np.full((200, 200, 3), (135, 165, 205), dtype=np.uint8)
    if variant == 0:
        cv2.ellipse(img, (100, 102), (58, 74), 0, 0, 360, (145, 175, 215), -1)
        cv2.circle(img, (75, 84), 8, (25, 25, 25), -1)
        cv2.circle(img, (125, 84), 8, (25, 25, 25), -1)
        cv2.line(img, (100, 86), (100, 114), (90, 110, 145), 4)
        cv2.ellipse(img, (100, 136), (22, 8), 0, 0, 180, (70, 75, 120), 4)
    else:
        cv2.ellipse(img, (100, 102), (48, 82), 0, 0, 360, (95, 115, 145), -1)
        cv2.rectangle(img, (64, 76), (86, 90), (15, 15, 15), -1)
        cv2.rectangle(img, (114, 76), (136, 90), (15, 15, 15), -1)
        cv2.line(img, (100, 82), (100, 120), (40, 45, 70), 6)
        cv2.line(img, (76, 138), (124, 138), (35, 35, 65), 6)
    return cv2.GaussianBlur(img, (3, 3), 0.6)


class Stage4ArcfaceAndAlignmentTests(unittest.TestCase):
    def test_5pt_landmark_alignment_canonical_112x112_and_fallback(self) -> None:
        face = _make_face_crop(0)
        tilted_pts = np.array(
            [
                [72.0, 80.0],
                [128.0, 88.0],
                [98.0, 114.0],
                [76.0, 134.0],
                [122.0, 140.0],
            ],
            dtype=np.float32,
        )
        with patch.object(ekyc_ktp_service, "extract_5pt_landmarks", return_value=tilted_pts):
            aligned, used_align = ekyc_ktp_service.align_face_5pt(face, output_size=(112, 112))
        self.assertTrue(used_align)
        self.assertEqual(aligned.shape, (112, 112, 3))

        with patch.object(ekyc_ktp_service, "extract_5pt_landmarks", return_value=None):
            fallback_img, used_fb = ekyc_ktp_service.align_face_5pt(face, output_size=(112, 112))
        self.assertFalse(used_fb)
        self.assertEqual(fallback_img.shape, (112, 112, 3))

    def test_swappable_backend_arcface_onnx_and_automatic_facenet_fallback(self) -> None:
        onnx_path = PROJECT_ROOT / "models" / "arcface_w600k_r50.onnx"
        self.assertTrue(onnx_path.exists(), "ArcFace ONNX model must exist in models/arcface_w600k_r50.onnx")

        face_a = _make_face_crop(0)
        face_a_bright = np.clip(face_a.astype(np.int16) + 8, 0, 255).astype(np.uint8)
        face_b = _make_face_crop(1)

        with tempfile.TemporaryDirectory() as tmpdir:
            ktp_p = os.path.join(tmpdir, "ktp.jpg")
            selfie_same_p = os.path.join(tmpdir, "selfie_same.jpg")
            selfie_diff_p = os.path.join(tmpdir, "selfie_diff.jpg")
            cv2.imwrite(ktp_p, face_a)
            cv2.imwrite(selfie_same_p, face_a_bright)
            cv2.imwrite(selfie_diff_p, face_b)

            # 1. ArcFace ONNX CPU backend (same vs distinct)
            with patch.dict(
                os.environ,
                {"FACE_BACKEND": "arcface_onnx", "ARCFACE_ONNX_PATH": str(onnx_path)},
                clear=False,
            ):
                backend, fb = ekyc_ktp_service.resolve_face_backend()
                self.assertEqual(backend, "arcface_onnx")
                self.assertFalse(fb)

                with patch.object(ekyc_ktp_service, "crop_face", side_effect=[face_a, face_a_bright]):
                    res_same = ekyc_ktp_service.compare_biometric_faces(ktp_p, selfie_same_p)

                with patch.object(ekyc_ktp_service, "crop_face", side_effect=[face_a, face_b]):
                    res_diff = ekyc_ktp_service.compare_biometric_faces(ktp_p, selfie_diff_p)

            self.assertEqual(res_same["biometric_backend"], "arcface_onnx")
            self.assertFalse(res_same["biometric_fallback_used"])
            self.assertTrue(res_same["is_match"])
            self.assertGreater(res_same["cosine_similarity"], res_diff["cosine_similarity"])
            self.assertLess(res_same["l2_distance"], res_diff["l2_distance"])

            # 2. Automatic fallback to FaceNet when .onnx file is missing
            missing_onnx = os.path.join(tmpdir, "missing_arcface.onnx")
            with patch.dict(
                os.environ,
                {"FACE_BACKEND": "arcface_onnx", "ARCFACE_ONNX_PATH": missing_onnx},
                clear=False,
            ):
                backend_fb, used_fb = ekyc_ktp_service.resolve_face_backend()
                self.assertEqual(backend_fb, "facenet")
                self.assertTrue(used_fb)

                with patch.object(ekyc_ktp_service, "crop_face", side_effect=[face_a, face_a_bright]):
                    res_fb = ekyc_ktp_service.compare_biometric_faces(ktp_p, selfie_same_p)

            self.assertEqual(res_fb["biometric_backend"], "facenet")
            self.assertTrue(res_fb["biometric_fallback_used"])
            self.assertTrue(res_fb["is_match"])

            # 3. Explicit FaceNet mode
            with patch.dict(os.environ, {"FACE_BACKEND": "facenet"}, clear=False):
                backend_fn, used_fn_fb = ekyc_ktp_service.resolve_face_backend()
                self.assertEqual(backend_fn, "facenet")
                self.assertFalse(used_fn_fb)


if __name__ == "__main__":
    unittest.main(verbosity=2)
