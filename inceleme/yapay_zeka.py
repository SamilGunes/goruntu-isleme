from io import BytesIO

import numpy as np
from PIL import Image

from .onnx import oturum
from .sonuc import AnalizHatasi

EFFICIENT = "AI Image Analyzer · EfficientNet-B0"
SWIN = "Organika SDXL Detector · Swin Transformer"
KAPSAM = {
    EFFICIENT: "Fotoğraflar ile GAN ve difüzyon modellerinin ürettiği görüntüleri ayırmak üzere eğitildi. Skor, merkezdeki kare kırpımdan gelir.",
    SWIN: "Wikimedia görüntüleri ve bunlara karşılık SDXL ile üretilen görüntüler üzerinde ince ayar yapıldı. Skor tüm karenin yeniden boyutlandırılmış hâlinden gelir.",
}


def siniflandir(model, image, fotograf):
    if not fotograf:
        raise AnalizHatasi("Kapsam dışı. Seçilen içerik türü belge, çizim veya grafiktir.")
    if min(image.size) < 32 or image.getcolors(1) is not None:
        raise AnalizHatasi("Kapsam dışı. Kare tek renkli veya kısa kenarı 32 pikselden küçük.")
    if model == EFFICIENT:
        w, h = image.size
        side = min(w, h)
        x, y = (w - side) // 2, (h - side) // 2
        crop = image.crop((x, y, x + side, y + side)).resize((256, 256), Image.Resampling.LANCZOS)
        buf = BytesIO()
        crop.save(buf, "JPEG", quality=95)
        buf.seek(0)
        with Image.open(buf) as jpeg:
            sample = jpeg.convert("RGB").resize((192, 192), Image.Resampling.BILINEAR)
        sess = oturum("detector_v2.onnx")
    elif model == SWIN:
        sample = image.resize((224, 224), Image.Resampling.BICUBIC)
        sess = oturum("sdxl-detector.onnx")
    else:
        raise ValueError(model)
    x = np.asarray(sample, dtype=np.float32) / 255
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    inputs = {sess.get_inputs()[0].name: np.ascontiguousarray(x.transpose(2, 0, 1)[None])}
    output = sess.run([sess.get_outputs()[0].name], inputs)[0].reshape(2)
    if model == SWIN:
        # config.id2label[0] == artificial. ONNX çıktısı iki ham logit içerir.
        exp = np.exp(output - output.max())
        score = exp[0] / exp.sum()
    else:
        # EfficientNet dışa aktarımı [P(real), P(AI)] döndürür.
        score = output[1]
    if not 0 <= score <= 1:
        raise AnalizHatasi("Model geçerli bir sınıf skoru döndürmedi.")
    return float(score)
