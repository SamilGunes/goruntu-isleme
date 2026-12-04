"""YZM 320 White Box testleri. Proje kökünde çalıştır: python -m unittest -v test_white_box"""
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, PngImagePlugin

from inceleme import analiz, dosya, onnx, yapay_zeka


def goruntu_baytlari(bicim, **ayarlar):
    with BytesIO() as tampon, Image.new("RGB", (8, 8), "white") as gorsel:
        gorsel.save(tampon, format=bicim, **ayarlar)
        return tampon.getvalue()


class WhiteBoxTestleri(unittest.TestCase):
    def test_wb01_dosya_dogrulama_kabul_ve_hata_dallari(self):
        """Geçerli PNG kabul edilir, geçersiz girdiler etiket taramasına gitmez."""
        png = goruntu_baytlari("PNG")
        belge = dosya.dogrula(png)
        self.assertEqual((belge.bicim, belge.kareler), ("PNG", 1))

        with patch.object(dosya, "tara", wraps=dosya.tara) as tara:
            for veri, mesaj in (
                (goruntu_baytlari("BMP"), "Desteklenmeyen biçim"),
                (b"bozuk goruntu", "Dosya okunamadı"),
            ):
                with self.subTest(mesaj=mesaj):
                    with self.assertRaisesRegex(dosya.DosyaHatasi, mesaj):
                        dosya.dogrula(veri)

            with patch.object(dosya, "MAX_BYTES", len(png) - 1):
                with self.assertRaisesRegex(dosya.DosyaHatasi, "Dosya 25 MB sınırını aşıyor"):
                    dosya.dogrula(png)
            tara.assert_not_called()

    def test_wb02_etiket_tarama_pozitif_ve_negatif_dallar(self):
        """Özgün EXIF/PNG alanları okunur ve olumsuz değerler elenir."""
        exif = Image.Exif()
        exif[305] = "Adobe Firefly"
        png = PngImagePlugin.PngInfo()
        png.add_text("Software", "Stable Diffusion")
        png.add_text("AIGenerated", "false")

        for veri, beklenen in (
            (goruntu_baytlari("JPEG", exif=exif), [("EXIF/Software", "Adobe Firefly")]),
            (goruntu_baytlari("PNG", pnginfo=png), [("PNG/Software", "Stable Diffusion")]),
            (goruntu_baytlari("PNG"), []),
        ):
            with self.subTest(beklenen=beklenen):
                sonuc = dosya.dogrula(veri).etiketler
                self.assertIsNone(sonuc.hata)
                self.assertEqual(sonuc.deger, (beklenen, []))

    def test_wb03_swin_dosyasi_yokken_diger_analizler_suruyor(self):
        """Gerçek eksik-dosya dalı yalnızca Swin sonucuna hata yazar."""
        efficient_oturumu = Mock()
        efficient_oturumu.get_inputs.return_value = [SimpleNamespace(name="girdi")]
        efficient_oturumu.get_outputs.return_value = [SimpleNamespace(name="skor")]
        efficient_oturumu.run.return_value = [np.array([[0.75, 0.25]], dtype=np.float32)]
        kopya_sonucu = object()
        kisi_sonucu = object()

        def model_oturumu(dosya_adi):
            if dosya_adi == "detector_v2.onnx":
                return efficient_oturumu
            return onnx.oturum(dosya_adi)

        with TemporaryDirectory() as gecici, Image.new("RGB", (40, 40), "white") as gorsel:
            gorsel.putpixel((10, 10), (0, 0, 0))
            with (
                patch.object(onnx, "MODEL_DIR", Path(gecici)),
                patch.object(yapay_zeka, "oturum", side_effect=model_oturumu),
                patch.object(analiz, "goruntu_incele", side_effect=[kopya_sonucu, kisi_sonucu]) as incele,
            ):
                rapor = analiz.analiz_et(gorsel)
                self.assertEqual([c.args[0] for c in incele.call_args_list], ["kopya", "kisiler"])

        swin = rapor["modeller"][yapay_zeka.SWIN]
        self.assertIsNone(swin.deger)
        self.assertIn("Model dosyası eksik (sdxl-detector.onnx)", swin.hata)
        efficient = rapor["modeller"][yapay_zeka.EFFICIENT]
        self.assertIsNone(efficient.hata)
        self.assertAlmostEqual(efficient.deger, 0.25)
        efficient_oturumu.run.assert_called_once()
        self.assertIs(rapor["kopya"].deger, kopya_sonucu)
        self.assertIsNone(rapor["kopya"].hata)
        self.assertIs(rapor["kisiler"].deger, kisi_sonucu)
        self.assertIsNone(rapor["kisiler"].hata)


if __name__ == "__main__":
    unittest.main()
