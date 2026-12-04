from functools import lru_cache

from setup_models import MODEL_DIR
from .sonuc import AnalizHatasi


@lru_cache(maxsize=3)
def oturum(filename):
    path = MODEL_DIR / filename
    if not path.is_file():
        raise AnalizHatasi(f"Model dosyası eksik ({filename}). Kurulum için setup_models.py çalıştırın.")
    try:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise AnalizHatasi(f"Model yüklenemedi ({filename}). ONNX Runtime ve model kurulumunu denetleyin.") from exc
