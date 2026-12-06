import unittest
from datetime import datetime, timedelta, timezone
from io import BytesIO
from unittest.mock import patch

from c2pa import Builder, Context, C2paSignerInfo, Signer
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from PIL import Image

from inceleme import dosya, kimlik_bilgisi
from inceleme.sonuc import AnalizHatasi
from test_white_box import goruntu_baytlari


def sertifika_uret(anahtar, ad, kok=None):
    simdi = datetime.now(timezone.utc)
    konu = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, ad)])
    imzalayan, imza_anahtari = kok if kok else (None, anahtar)
    ca = imzalayan is None
    belge = (
        x509.CertificateBuilder().subject_name(konu).issuer_name(konu if ca else imzalayan.subject)
        .public_key(anahtar.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(simdi - timedelta(days=1)).not_valid_after(simdi + timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=ca, path_length=0 if ca else None), critical=True)
        .add_extension(x509.KeyUsage(not ca, False, False, False, False, ca, ca, False, False), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(anahtar.public_key()), critical=False)
    )
    if not ca:
        belge = belge.add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(imza_anahtari.public_key()), critical=False,
        ).add_extension(
            x509.ExtendedKeyUsage([x509.ObjectIdentifier("1.3.6.1.4.1.62558.2.1")]), critical=False,
        )
    return belge.sign(imza_anahtari, hashes.SHA256())


class ContentCredentialsTestleri(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kok_anahtari = ec.generate_private_key(ec.SECP256R1())
        kok = sertifika_uret(kok_anahtari, "Content Credentials test CA")
        anahtar = ec.generate_private_key(ec.SECP256R1())
        sertifika = sertifika_uret(anahtar, "Content Credentials test signer", (kok, kok_anahtari))
        kok_pem = kok.public_bytes(serialization.Encoding.PEM)
        zincir = sertifika.public_bytes(serialization.Encoding.PEM) + kok_pem
        gizli_anahtar = anahtar.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
        )
        cls.ayarlar = kimlik_bilgisi.yerel_ayarlar()
        cls.ayarlar["trust"] = {"anchors": [{"trust_kind": "manifest", "trust_anchors": kok_pem.decode()}]}
        manifest = {"claim_version": 2, "assertions": [{"label": "c2pa.actions", "data": {"actions": [{
            "action": "c2pa.created",
            "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
        }]}}]}
        exif = Image.Exif()
        exif[305] = "Adobe Firefly"
        bilgi = C2paSignerInfo("es256", zincir, gizli_anahtar, None)
        with (
            Context.from_dict(cls.ayarlar) as context,
            Signer.from_info(bilgi) as signer,
            Builder(manifest, context=context) as builder,
            BytesIO(goruntu_baytlari("JPEG", exif=exif)) as kaynak,
            BytesIO() as hedef,
        ):
            builder.sign(signer, "image/jpeg", kaynak, hedef)
            cls.imzali_jpeg = hedef.getvalue()

    def test_iptc_kaynak_turu_tam_tanimlayici_ile_eslesir(self):
        yol = "cv.iptc.org/newscodes/digitalsourcetype/"
        tur = "trainedAlgorithmicMedia"
        ornekler = [
            (f"http://{yol}{tur}", (tur,)),
            (f"https://{yol}{tur}", (tur,)),
            (f"ftp://{yol}{tur}", ()),
            (f"https://cv.iptc.org.example/newscodes/digitalsourcetype/{tur}", ()),
            (f"https://{yol}{tur}?ref=test", ()),
            (f"https://{yol}{tur}#test", ()),
        ]
        for kaynak, beklenen in ornekler:
            with self.subTest(kaynak=kaynak):
                manifest = {"assertions": [{"label": "c2pa.actions", "data": {
                    "actions": [{"digitalSourceType": kaynak}],
                }}]}
                self.assertEqual(kimlik_bilgisi.uretim_bildirimleri(manifest), beklenen)

    def test_manifest_yok(self):
        sonuc = dosya.dogrula(goruntu_baytlari("JPEG")).content_credentials
        self.assertIsNone(sonuc.hata)
        self.assertEqual(sonuc.deger.durum, "yok")

    def test_imza_ve_dosya_bagi_dogrulanir(self):
        with patch.object(kimlik_bilgisi, "yerel_ayarlar", return_value=self.ayarlar):
            kayit = kimlik_bilgisi.jpeg_incele(self.imzali_jpeg)
        self.assertEqual(kayit.durum, "dogrulandi")
        self.assertEqual(kayit.bildirimler, ("trainedAlgorithmicMedia",))

    def test_icerik_degistiginde_manifest_dogrulanamaz(self):
        # COM bölümü JPEG'i okunabilir bırakır ve imzalı içeriğin özetini değiştirir.
        jpeg = self.imzali_jpeg[:2] + b"\xff\xfe\x00\x06test" + self.imzali_jpeg[2:]
        with patch.object(kimlik_bilgisi, "yerel_ayarlar", return_value=self.ayarlar):
            belge = dosya.dogrula(jpeg, "Gemini_Generated_Image_test.jpg")
        kayit = belge.content_credentials.deger
        self.assertEqual(kayit.durum, "dogrulanamadi")
        self.assertIn("assertion.dataHash.mismatch", kayit.nedenler)
        self.assertEqual(kayit.bildirimler, ("trainedAlgorithmicMedia",))
        self.assertEqual(belge.etiketler.deger, ([("EXIF/Software", "Adobe Firefly")], []))
        self.assertEqual(belge.dosya_adi_ipucu, "Gemini_Generated_Image_test.jpg")

    def test_c2pa_hatasi_exif_sonucunu_engellemez(self):
        with patch.object(dosya, "jpeg_incele", side_effect=AnalizHatasi("C2PA test hatası")):
            belge = dosya.dogrula(self.imzali_jpeg)
        self.assertEqual(belge.content_credentials.hata, "C2PA test hatası")
        self.assertEqual(belge.etiketler.deger, ([("EXIF/Software", "Adobe Firefly")], []))

    def test_dosya_adi_ipucu_gomulu_etiket_bulgusu_degildir(self):
        ad = "Gemini_Generated_Image_ornek42.png"
        belge = dosya.dogrula(goruntu_baytlari("PNG"), ad)
        self.assertEqual(belge.dosya_adi_ipucu, ad)
        self.assertEqual(belge.etiketler.deger, ([], []))
