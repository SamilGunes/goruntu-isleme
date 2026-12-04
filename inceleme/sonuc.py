from dataclasses import dataclass
import logging


class AnalizHatasi(Exception):
    """Kullanıcıya gösterilebilecek bileşen hatası."""


@dataclass
class Sonuc:
    deger: object = None
    hata: str | None = None


def calistir(islem, *args):
    try:
        return Sonuc(deger=islem(*args))
    except AnalizHatasi as exc:
        return Sonuc(hata=str(exc))
    except Exception:
        logging.exception("Analiz tamamlanamadı: %s", islem.__name__)
        return Sonuc(hata="Bu inceleme tamamlanamadı. Teknik ayrıntılar yerel terminalde.")
