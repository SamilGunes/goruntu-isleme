from io import BytesIO
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from inceleme import analiz, kopya
from inceleme.sonuc import AnalizHatasi


def sahne():
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (400, 600, 3), dtype=np.uint8)


class KopyaTestleri(unittest.TestCase):
    def test_kopyasiz(self):
        report = kopya.incele(Image.fromarray(sahne()))
        self.assertGreaterEqual(report["key_count"], 16)
        self.assertEqual(report["pixels"], 0)

    def test_kontrollu_kopyalar(self):
        for kind in ("normal", "jpeg", "donuk", "olcek", "coklu"):
            with self.subTest(kind=kind):
                rgb = sahne()
                truth = np.zeros(rgb.shape[:2], bool)
                tile = rgb[40:180, 40:180].copy()
                truth[40:180, 40:180] = True
                if kind == "donuk":
                    tile = cv2.rotate(tile, cv2.ROTATE_90_CLOCKWISE)
                if kind == "olcek":
                    tile = cv2.resize(tile, (175, 175))
                h, w = tile.shape[:2]
                rgb[180:180+h, 350:350+w] = tile
                truth[180:180+h, 350:350+w] = True
                if kind == "coklu":
                    rgb[210:340, 60:190] = rgb[20:150, 390:520]
                    truth[210:340, 60:190] = truth[20:150, 390:520] = True
                if kind == "jpeg":
                    rgb = cv2.imdecode(cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 85])[1], 1)
                report = kopya.incele(Image.fromarray(rgb))
                mask = np.asarray(report["mask"]) > 0
                hits = np.count_nonzero(mask & truth)
                iou = hits / np.count_nonzero(mask | truth)
                self.assertEqual(report["pixels"], mask.sum())
                self.assertEqual(len(report["rows"]), 2 if kind == "coklu" else 1)
                self.assertGreater(iou, 0.35)
                self.assertGreater(hits / mask.sum(), 0.95)

    def test_yetersiz_ozellik(self):
        for gray in (np.zeros((256, 256), np.uint8), np.tile(np.arange(256, dtype=np.uint8), (256, 1))):
            report = kopya.incele(Image.fromarray(gray).convert("RGB"))
            self.assertLess(report["key_count"], 16)

    def test_tekrarli_desen(self):
        y, x = np.indices((400, 600))
        motif = np.uint8(128 + 55*np.cos(x*np.pi/12) + 55*np.cos(y*np.pi/12))
        self.assertEqual(kopya.incele(Image.fromarray(motif).convert("RGB"))["rows"], [])

    def test_cakisma_ve_olcek(self):
        a = np.int32([[[1, 1]], [[5, 1]], [[5, 5]], [[1, 5]]])
        mask, rows, area = kopya.alan_raporu([([a, a], 8)], (10, 10), (30, 50))
        self.assertEqual(mask.size, (30, 50))
        self.assertEqual(area, 13 * 21)
        self.assertAlmostEqual(rows[0]["A (%)"], 100 * area / 1500)
        self.assertTrue(0 <= rows[0]["A (%)"] <= 100)

    def test_modul_hatasi(self):
        with patch.object(kopya, "incele", side_effect=AnalizHatasi("test")), \
                patch("inceleme.kisiler.incele", return_value="ok"), \
                patch.object(analiz.yapay_zeka, "siniflandir", return_value=0.5):
            report = analiz.analiz_et(Image.new("RGB", (32, 32)))
        self.assertEqual(report["kopya"].hata, "test")
        self.assertEqual(report["kisiler"].deger, "ok")
        self.assertTrue(all(model.deger == 0.5 for model in report["modeller"].values()))

    def test_gif_kare_degisimi(self):
        upload = BytesIO()
        upload.name = "iki.gif"
        Image.new("RGB", (32, 32)).save(upload, "GIF", save_all=True,
                                       append_images=[Image.new("RGB", (32, 32), "white")])
        with patch("streamlit.file_uploader", return_value=upload):
            app = AppTest.from_file("app.py", default_timeout=30).run()
            app.session_state["rapor"] = {}
            app.number_input[0].set_value(2).run()
        self.assertFalse(app.exception)
        self.assertNotIn("rapor", app.session_state)
        self.assertEqual(app.session_state["kare"][0], 2)
