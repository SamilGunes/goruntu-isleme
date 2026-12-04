from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from setup_models import MODEL_DIR
from .onnx import oturum
from .sonuc import AnalizHatasi, calistir

YUZ = "face-detection-retail-0004"
YAS = "age-gender-recognition-retail-0013"
Box = tuple[int, int, int, int]


@dataclass
class Kisi:
    kutu: Box
    yuz: Box | None = None
    yas: int | None = None
    neden: str = "Eşleşen görünür yüz bulunamadı."


@lru_cache(maxsize=2)
def model(name):
    path = MODEL_DIR / f"{name}.xml"
    if not path.is_file() or not path.with_suffix(".bin").is_file():
        raise AnalizHatasi(f"Model dosyası eksik ({name}). Kurulum için setup_models.py çalıştırın.")
    try:
        from openvino import Core
        return Core().compile_model(str(path), "CPU", {"INFERENCE_NUM_THREADS": 4})
    except Exception as exc:
        raise AnalizHatasi(f"Model yüklenemedi ({name}). OpenVINO ve model kurulumunu denetleyin.") from exc


def cikarim(name, image, output=None):
    net = model(name)
    _, _, height, width = net.input().shape
    rgb = image.resize((int(width), int(height)), Image.Resampling.BILINEAR)
    bgr = np.asarray(rgb, dtype=np.float32)[:, :, ::-1]
    inputs = np.ascontiguousarray(bgr.transpose(2, 0, 1)[None])
    result = net.create_infer_request().infer(inputs)
    return result[net.output(output) if output else net.output(0)]


def kisi_kutulari(image):
    sess = oturum("yolox_s.onnx")
    w, h = image.size
    scale = min(640 / w, 640 / h)
    size = (max(1, int(w*scale)), max(1, int(h*scale)))
    pixels = np.full((640, 640, 3), 114, np.float32)
    pixels[:size[1], :size[0]] = cv2.resize(np.asarray(image), size)
    tensor = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
    rows = sess.run(None, {sess.get_inputs()[0].name: tensor})[0][0]
    # OpenCV Zoo YOLOX-S: 80 COCO sınıfının ilki person.
    scores = rows[:, 4] * rows[:, 5]
    mask = (rows[:, 5:].argmax(axis=1) == 0) & (scores >= 0.40)
    if not mask.any():
        return []
    grids, strides = [], []
    for stride in (8, 16, 32):
        axis = np.arange(640 // stride)
        grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        grids.append(grid)
        strides.append(np.full((len(grid), 1), stride))
    steps = np.vstack(strides)[mask] / scale
    centers = (rows[mask, :2] + np.vstack(grids)[mask]) * steps
    sizes = np.exp(rows[mask, 2:4]) * steps
    rects = np.column_stack((centers - sizes/2, sizes))
    keep = cv2.dnn.NMSBoxes(rects.tolist(), scores[mask].tolist(), 0.40, 0.45)
    boxes = []
    for i in np.asarray(keep).ravel():
        x, y, bw, bh = rects[i]
        box = np.rint(np.clip([x, y, x+bw, y+bh], 0, [w, h, w, h])).astype(int)
        if box[2] > box[0] and box[3] > box[1]:
            boxes.append(tuple(map(int, box)))
    return sorted(boxes)


def yuz_kutulari(image):
    rows = cikarim(YUZ, image).reshape(-1, 7)
    w, h = image.size
    found = []
    for batch, label, score, left, top, right, bottom in rows:
        if batch < 0 or label != 1 or score < 0.60:
            continue
        x, y, r, b = (np.clip([left, top, right, bottom], 0, 1) * [w, h, w, h]).round().astype(int)
        if r > x and b > y:
            found.append(((int(x), int(y), int(r), int(b)), float(score)))
    return found


def yuzleri_bul(image, people):
    candidates = yuz_kutulari(image)
    for person in people:
        x, y, r, b = person.kutu
        upper = image.crop((x, y, r, min(b, y + max(1, round((b-y) * 0.65)))))
        for (a, t, c, d), score in yuz_kutulari(upper):
            candidates.append(((x+a, y+t, x+c, y+d), score))
    rects = [(a, b, c-a, d-b) for (a, b, c, d), _ in candidates]
    scores = [s for _, s in candidates]
    keep = cv2.dnn.NMSBoxes(rects, scores, 0.59, 0.35)
    return [candidates[int(i)][0] for i in np.asarray(keep).ravel()]


def eslestir(people, faces):
    matches = []
    for i, person in enumerate(people):
        x, y, r, b = person.kutu
        for j, (a, t, c, d) in enumerate(faces):
            cx, cy = (a+c)/2, (t+d)/2
            overlap = max(0, min(c, r) - max(x, a)) * max(0, min(d, b) - max(t, y))
            cover = overlap / ((c-a) * (d-t))
            if cover < 0.75 or not (x <= cx <= r and y <= cy <= y + (b-y)*0.68):
                continue
            cost = abs((cx-x)/(r-x) - 0.5) + abs((cy-y)/(b-y) - 0.19) + (1-cover)
            matches.append((cost, i, j))
    used = set()
    for _, i, j in sorted(matches):
        if people[i].yuz is None and j not in used:
            people[i].yuz = faces[j]
            used.add(j)


def yas_hesapla(face):
    if face.width < 62:
        raise AnalizHatasi("Yüz, yaş modeli için küçük (en az 62 piksel genişlik gerekir).")
    value = float(cikarim(YAS, face, "fc3_a").item()) * 100
    if not 18 <= value <= 75:
        raise AnalizHatasi("Çıktı modelin desteklediği 18–75 yaş aralığının dışında.")
    return round(value)


def incele(image):
    people = [Kisi(kutu=box) for box in kisi_kutulari(image)]
    warning = None
    if people:
        faces = calistir(yuzleri_bul, image, people)
        if faces.hata:
            warning = faces.hata
            for person in people:
                person.neden = "Yüz analizi çalıştırılamadı."
        else:
            eslestir(people, faces.deger)
            for person in people:
                if person.yuz is not None:
                    age = calistir(yas_hesapla, image.crop(person.yuz))
                    person.yas = age.deger
                    person.neden = age.hata or ""
    view = image.copy()
    view.thumbnail((1400, 1000), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(view)
    sx, sy = view.width / image.width, view.height / image.height
    for number, person in enumerate(people, start=1):
        for box, color in ((person.kutu, "#006859"), (person.yuz, "#D96B23")):
            if box is None:
                continue
            bounds = tuple(round(v * s) for v, s in zip(box, (sx, sy, sx, sy)))
            draw.rectangle(bounds, outline=color, width=3)
        x, y = round(person.kutu[0]*sx), round(person.kutu[1]*sy)
        draw.rectangle((x, y, x+32, y+22), fill="#006859")
        draw.text((x+3, y+2), str(number), fill="white", font_size=16)
    return view, people, warning
