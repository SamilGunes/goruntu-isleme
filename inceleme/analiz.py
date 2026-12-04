from importlib import import_module

from . import yapay_zeka
from .sonuc import calistir


def goruntu_incele(modul, image):
    # OpenCV'nin yerel kitaplığı yüklenemezse bağımsız ONNX ve etiket sonuçları korunur.
    return import_module(f".{modul}", __package__).incele(image)


def analiz_et(image, fotograf=True):
    return {
        "kopya": calistir(goruntu_incele, "kopya", image),
        "modeller": {name: calistir(yapay_zeka.siniflandir, name, image, fotograf)
                     for name in yapay_zeka.KAPSAM},
        "kisiler": calistir(goruntu_incele, "kisiler", image),
    }
