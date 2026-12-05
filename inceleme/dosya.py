from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageOps

from .etiket import dosya_adi_ipucu, tara
from .kimlik_bilgisi import jpeg_incele
from .sonuc import Sonuc, calistir

MAX_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 20_000_000


class DosyaHatasi(ValueError):
    pass


@dataclass
class Belge:
    bicim: str
    kareler: int
    etiketler: Sonuc
    dosya_adi_ipucu: str | None = None
    content_credentials: Sonuc | None = None


def sinir(image):
    if image.width * image.height > MAX_PIXELS:
        raise DosyaHatasi("Görüntü çok büyük. En fazla 20 megapiksel yükleyebilirsiniz.")


def dogrula(data, dosya_adi=None):
    if len(data) > MAX_BYTES:
        raise DosyaHatasi("Dosya 25 MB sınırını aşıyor.")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG", "GIF"}:
                raise DosyaHatasi("Desteklenmeyen biçim. JPEG, PNG veya GIF yükleyin.")
            sinir(image)
            bicim = image.format
            image.verify()
        with Image.open(BytesIO(data)) as image:
            kareler = image.n_frames if bicim == "GIF" else 1
            image.seek(0)
            image.load()
        return Belge(
            bicim, kareler, calistir(tara, data), dosya_adi_ipucu(dosya_adi),
            content_credentials=calistir(jpeg_incele, data) if bicim == "JPEG" else None,
        )
    except DosyaHatasi:
        raise
    except Exception as exc:
        raise DosyaHatasi("Dosya okunamadı. Bozuk veya desteklenmeyen bir görüntü olabilir.") from exc


def kare_oku(data, index=0):
    try:
        with Image.open(BytesIO(data)) as image:
            image.seek(index)
            sinir(image)
            image.load()
            frame = ImageOps.exif_transpose(image)
            if frame.has_transparency_data:
                rgba = frame.convert("RGBA")
                white = Image.new("RGB", rgba.size, "white")
                white.paste(rgba, mask=rgba.getchannel("A"))
                return white
            return frame.convert("RGB")
    except Exception as exc:
        raise DosyaHatasi("Seçilen kare okunamadı. Dosya bozuk olabilir.") from exc
