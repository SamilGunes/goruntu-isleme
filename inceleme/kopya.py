import cv2
import numpy as np
from PIL import Image


def adaylar(gray):
    orb = cv2.ORB_create(nfeatures=5500, scaleFactor=1.15, nlevels=12, fastThreshold=10, edgeThreshold=16)
    keys, desc = orb.detectAndCompute(gray, None)
    if desc is None or len(keys) < 16:
        return [], len(keys)
    points = np.float32([k.pt for k in keys])
    distance = max(18, 0.035 * np.hypot(*gray.shape))
    neighbors = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc, desc, k=8)
    best = {}
    for i, row in enumerate(neighbors):
        far = [m for m in row if np.linalg.norm(points[i] - points[m.trainIdx]) >= distance]
        if len(far) >= 2 and far[0].distance <= 52 and far[0].distance < 0.78 * far[1].distance:
            best[i] = far[0].trainIdx
    pairs = []
    for i, j in best.items():
        if i >= j or best.get(j) != i:
            continue
        a, b = points[i], points[j]
        axis = np.argmax(np.abs(b - a))
        pairs.append((a, b) if a[axis] < b[axis] else (b, a))
    return pairs, len(keys)


def yerel_gruplar(pairs, radius):
    # İki uçta da komşuluk aranır. Aynı kaymayla eşleşen uzak nesneler birleşmez.
    kalan = set(range(len(pairs)))
    while kalan:
        group = [kalan.pop()]
        for i in group:
            if not kalan:
                break
            idx = np.array(sorted(kalan))
            distances = np.linalg.norm(pairs[idx] - pairs[i], axis=2)
            near = idx[np.max(distances, axis=1) <= radius].tolist()
            group.extend(near)
            kalan.difference_update(near)
        if len(group) >= 8:
            yield pairs[group]


def bolge_ekle(groups, hulls, count):
    # Farklı ORB ölçeklerinde aynı iki alan birden çok RANSAC turunda bulunabilir.
    for i, (previous, total) in enumerate(groups):
        for ordered in (hulls, hulls[::-1]):
            overlaps = [cv2.intersectConvexConvex(a, b)[0] / min(cv2.contourArea(a), cv2.contourArea(b))
                        for a, b in zip(previous, ordered)]
            if min(overlaps) >= 0.35:
                merged = [cv2.convexHull(np.vstack((a, b))) for a, b in zip(previous, ordered)]
                groups[i] = (merged, total + count)
                return
    groups.append((hulls, count))


def tekrarli_doku(gray, points):
    # Yakındaki üçüncü bir konumda da neredeyse aynı yama varsa eşleşme belirsizdir.
    repeated = 0
    for x, y in np.rint(points).astype(int):
        patch = gray[y-8:y+9, x-8:x+9]
        left, top = max(0, x-48), max(0, y-48)
        window = gray[top:y+49, left:x+49]
        scores = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
        cx, cy = x-8-left, y-8-top
        scores[max(0, cy-8):cy+9, max(0, cx-8):cx+9] = 0
        repeated += scores.max() > 0.97
    return repeated > len(points) / 2

def alan_raporu(groups, view_size, size):
    width, height = size
    scale = np.array(size) / view_size
    mask = np.zeros((height, width), np.uint8)
    rows = []
    for number, (hulls, count) in enumerate(groups, 1):
        row = {"Çift": number, "RANSAC eşleşmesi": count}
        for label, hull in zip("AB", hulls):
            polygon = np.rint((hull + 0.5) * scale - 0.5).astype(np.int32)
            x, y, w, h = cv2.boundingRect(polygon)
            local = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(local, polygon - np.int32([x, y]), 255)
            region = mask[y:y+h, x:x+w]
            np.maximum(region, local, out=region)
            area = cv2.countNonZero(local)
            row[f"{label} (x, y, w, h)"] = f"{x}, {y}, {w}, {h}"
            row[f"{label} (piksel)"] = area
            row[f"{label} (%)"] = 100 * area / mask.size
        rows.append(row)
    return Image.fromarray(mask), rows, cv2.countNonZero(mask)


def incele(image):
    view = image.copy()
    view.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    rgb = np.array(view)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    pairs, key_count = adaylar(gray)
    rest = np.float32(pairs)
    groups = []
    for _ in range(5):
        if len(rest) < 8:
            break
        affine, mask = cv2.estimateAffinePartial2D(rest[:, 0].copy(), rest[:, 1].copy(),
                                                   method=cv2.RANSAC, ransacReprojThreshold=3,
                                                   maxIters=3000, confidence=0.995)
        if affine is None or mask is None or mask.sum() < 8:
            break
        selected = mask.ravel().astype(bool)
        inliers, rest = rest[selected], rest[~selected]
        if not 0.55 <= np.linalg.norm(affine[:, 0]) <= 1.8:
            continue
        for group in yerel_gruplar(inliers, max(36, min(130, min(gray.shape) * 0.21))):
            hulls = [cv2.convexHull(np.int32(np.round(group[:, end]))) for end in (0, 1)]
            if min(cv2.contourArea(h) for h in hulls) < 130:
                continue
            if min(len(np.unique((group[:, end] // 8).astype(int), axis=0)) for end in (0, 1)) < 6:
                continue
            if tekrarli_doku(gray, group[:, 0]):
                continue
            bolge_ekle(groups, hulls, len(group))
    groups.sort(key=lambda g: -g[1])
    overlay = rgb.copy()
    colors = [(0, 121, 112), (184, 73, 29), (109, 70, 170), (36, 103, 166)]
    for i, (hulls, _) in enumerate(groups):
        color = colors[i % len(colors)]
        for end, hull in enumerate(hulls):
            cv2.fillConvexPoly(overlay, hull, color)
            cv2.polylines(rgb, [hull], True, color, 3, cv2.LINE_AA)
            x, y, _, _ = cv2.boundingRect(hull)
            y = max(20, y)
            cv2.rectangle(rgb, (x, y - 19), (x + 36, y), color, -1)
            cv2.putText(rgb, f"{i+1}{'AB'[end]}", (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, (255, 255, 255), 1, cv2.LINE_AA)
    mask, rows, pixels = alan_raporu(groups, view.size, image.size)
    return dict(marked=Image.fromarray(cv2.addWeighted(rgb, 0.8, overlay, 0.2, 0)),
                mask=mask, rows=rows, pixels=pixels, total=image.width * image.height,
                key_count=key_count, matches=sum(n for _, n in groups))
