"""Proje modellerini kaynak yayıncılarından indirip bütünlüklerini denetler."""
import hashlib
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent / "models"
OMZ = "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1"
SWIN = "https://huggingface.co/Organika/sdxl-detector/resolve/b37fede8562cb72b89ec201c0987f96ba21b518a"
EFF = "https://huggingface.co/ShayonSarker/ai-image-analyzer-weights/resolve/f29b77bb9f4acb6d80091f490fb6fbd3f1d309c0"
YOLOX = "https://huggingface.co/opencv/object_detection_yolox/resolve/78c368f74ce73ee28fc7a1be418a598c71b58b52"
FILES = {
    "sdxl-detector.onnx": (SWIN + "/onnx/model.onnx", "966487e0b8e43d35c803e7e6b794fb7164b1d9e23329388773a55f2b2bd4d1e4"),
    "detector_v2.onnx": (EFF + "/detector_v2.onnx", "ee833088b9c55b3c63a351bd38e5dccc1cbc6ce1fdc4ed9b6c7f9a32f1e84e5e"),
    "yolox_s.onnx": (YOLOX + "/object_detection_yolox_2022nov.onnx", "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"),
}
INTEL = {
    "face-detection-retail-0004": (
        "a7f8d1d41998503c4f3cdd8c12275f04f1736e5142127edcb4c76c3e17188499390574095a5b2a9dd78d3d0f77d02034",
        "394185d3e42c34d7f9d43229ec8f5755c07e19fd6469d23883e71707fdd8eb66d90cbd62248db90ff3ba1c94adac599b"),
    "age-gender-recognition-retail-0013": (
        "a3c4c149f644a8cbcf81fb9fe5c9eb2500c5a102c6dea8ed9ef748eb60e07a0205371d5a839f26592848433971ea8547",
        "667b71d543f455e5683c70de8ae6db303e8c2362b1e25d3b2539a2ce80bb689ccedefb79b2111b0b8cb6dafcbb2cc5b4"),
}
for name, digests in INTEL.items():
    for ext, digest in zip(("xml", "bin"), digests):
        filename = f"{name}.{ext}"
        FILES[filename] = (f"{OMZ}/{name}/FP16/{filename}", digest)


def verified(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha384" if len(digest) == 96 else "sha256").hexdigest() == digest


def install(name, url, digest):
    target = MODEL_DIR / name
    if verified(target, digest):
        print(f"Hazır: {name}")
        return
    for attempt in range(3):
        tmp = None
        try:
            print(f"İndiriliyor: {name}", flush=True)
            with tempfile.NamedTemporaryFile(dir=MODEL_DIR, delete=False, suffix=".part") as file:
                tmp = Path(file.name)
                with urllib.request.urlopen(url, timeout=90) as response:
                    shutil.copyfileobj(response, file, length=1024 * 1024)
            if not verified(tmp, digest):
                raise ValueError("Dosya bütünlük denetiminden geçemedi.")
            tmp.replace(target)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    MODEL_DIR.mkdir(exist_ok=True)
    failed = False
    for name, (url, digest) in FILES.items():
        try:
            install(name, url, digest)
        except (OSError, ValueError) as exc:
            print(f"{name} kurulamadı: {exc}", file=sys.stderr)
            failed = True
    sys.exit(int(failed))
