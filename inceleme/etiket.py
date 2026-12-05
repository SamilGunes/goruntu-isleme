import json
import re
from io import BytesIO
from pathlib import PureWindowsPath

from PIL import ExifTags, Image


ISARET = re.compile(
    r"\b(?:AI[-_ ]?generated|generated (?:by|with) AI|generative AI|AI[-_ ]?art|"
    r"yapay zek[âa]|stable[-_ ]?diffusion|midjourney|dall[·._ -]?e(?:\s*[23])?|"
    r"comfyui|automatic1111|invokeai|adobe firefly|diffusionbee|fooocus|generative fill|"
    r"(?:compositewith)?trainedalgorithmicmedia|algorithmicmedia)\b", re.I)
ALAN = re.compile(r"^(?:aigenerated|generatedbyai|aigenerator|aimodel|generativeaimodel|syntheticmedia)$", re.I)
OLUMLU_DEGIL = {"0", "false", "no", "none", "hayır", "yok", "off"}
URETIM_DOSYA_ADI = re.compile(r"Gemini_Generated_Image_[\w-]+\.(?:jpe?g|png|gif)", re.I)


def dosya_adi_ipucu(dosya_adi):
    if not dosya_adi:
        return None
    ad = PureWindowsPath(dosya_adi).name
    return ad if URETIM_DOSYA_ADI.fullmatch(ad) else None


def gif_xmp(data):
    # GIF89a uygulama uzantısı. XML baytları alt blok uzunluklarını da içerir.
    marker = b"\x21\xff\x0bXMP DataXMP"
    if marker not in data:
        return
    trailer = b"\x01" + bytes(range(255, -1, -1)) + b"\0"
    def tablo_uzunlugu(packed):
        return 3 * (2 << (packed & 7)) if packed & 128 else 0
    pos = 13 + tablo_uzunlugu(data[10])
    while pos < len(data) and data[pos] != 0x3b:
        xmp = data.startswith(marker, pos)
        if data[pos] == 0x2c:
            pos += 11 + tablo_uzunlugu(data[pos+9])
        elif data[pos] == 0x21:
            pos += len(marker) if xmp else 2
        else:
            break
        start = pos
        while pos < len(data) and data[pos]:
            pos += 1 + data[pos]
        pos += 1
        if xmp:
            packet = data[start:pos]
            if not packet.endswith(trailer):
                raise ValueError("Eksik GIF XMP sonlandırıcısı")
            yield packet[:-len(trailer)]


def jpeg_xmp(segments):
    header = b"http://ns.adobe.com/xmp/extension/\0"
    chunks = {}
    for key, segment in segments:
        if key == "APP1" and segment.startswith(header):
            body = segment[len(header):]
            guid = body[:32]
            size = int.from_bytes(body[32:36], "big")
            offset = int.from_bytes(body[36:40], "big")
            chunks.setdefault((guid, size), []).append((offset, body[40:]))
    for (_, size), parts in chunks.items():
        packet = bytearray()
        for offset, part in sorted(parts):
            if offset != len(packet):
                raise ValueError("Eksik XMP parçası")
            packet.extend(part)
        if len(packet) != size:
            raise ValueError("Eksik XMP paketi")
        yield bytes(packet)


def uretim_parametreleri(key, value):
    if key.casefold() == "parameters":
        return all(re.search(rf"\b{field}\s*:", value, re.I) for field in ("Steps", "Sampler", "Seed"))
    if key.casefold() in {"prompt", "workflow"} and "KSampler" in value:
        try:
            nodes = json.loads(value)
        except (ValueError, RecursionError):
            return False
        if isinstance(nodes, dict):
            workflow = nodes.get("nodes")
            entries = list(nodes.values())
            if isinstance(workflow, list):
                entries.extend(workflow)
            return any(isinstance(node, dict) and
                       (node.get("class_type") or node.get("type")) in ("KSampler", "KSamplerAdvanced")
                       for node in entries)
    return False


def metin(value, tag=""):
    if isinstance(value, bytes):
        if tag.startswith("XP"):
            return value.decode("utf-16le", errors="replace").strip("\0")
        if value.startswith(b"UNICODE\0"):
            value = value[8:]
            encoding = "utf-16" if value.startswith((b"\xfe\xff", b"\xff\xfe")) else (
                "utf-16-be" if value[:1] == b"\0" else "utf-16-le")
            return value.decode(encoding, errors="replace").strip("\0")
        return value.removeprefix(b"ASCII\0\0\0").decode("utf-8", errors="replace").strip("\0")
    return str(value).strip()


def tara(data):
    bulgular, uyarilar = [], []

    def alan(path, key, value):
        value = metin(value, key).strip()
        if not value or value.casefold() in OLUMLU_DEGIL:
            return
        named = ALAN.fullmatch(re.sub(r"[\W_]+", "", key))
        if named or ISARET.search(value) or ISARET.search(key) or uretim_parametreleri(key, value):
            bulgular.append((path, value))

    def xml_oku(packet):
        from defusedxml import ElementTree

        packet = packet.rstrip(b"\0 ") if isinstance(packet, bytes) else packet.rstrip("\0 ")
        root = ElementTree.fromstring(packet)

        def visit(node, path):
            key = node.tag.rsplit("}", 1)[-1]
            path = f"{path}/{key}"
            if node.text and node.text.strip():
                alan(path, key, node.text)
            for attr, val in node.attrib.items():
                attr = attr.rsplit("}", 1)[-1]
                alan(f"{path}/@{attr}", attr, val)
            for child in node:
                visit(child, path)
        visit(root, "XMP")

    with Image.open(BytesIO(data)) as original:
        packets = []
        try:
            exif = original.getexif()
            ifds = [("EXIF", exif)]
            if ExifTags.IFD.Exif in exif:
                ifds.append(("EXIF/ExifIFD", exif.get_ifd(ExifTags.IFD.Exif)))
            if ExifTags.IFD.GPSInfo in exif:
                ifds.append(("EXIF/GPS", exif.get_ifd(ExifTags.IFD.GPSInfo)))
            for prefix, fields in ifds:
                for number, value in fields.items():
                    key = ExifTags.TAGS.get(number, str(number))
                    if number == 700:
                        packets.append(value)
                    elif isinstance(value, (bytes, str)):
                        alan(f"{prefix}/{key}", key, value)
        except Exception:
            uyarilar.append("EXIF alanlarının bir bölümü okunamadı.")
        if original.format == "PNG":
            # Pillow .text özelliği IDAT sonrasındaki metin parçalarını da yükler.
            for key, value in original.text.items():
                if key.lower() in {"xml:com.adobe.xmp", "xmp"}:
                    packets.append(value)
                else:
                    alan(f"PNG/{key}", key, value)
        if original.info.get("xmp"):
            packets.append(original.info["xmp"])
        try:
            if original.format == "GIF":
                packets.extend(gif_xmp(data))
            if original.format == "JPEG":
                packets.extend(jpeg_xmp(original.applist))
        except (ValueError, IndexError):
            uyarilar.append("Bir XMP uzantısı eksik veya bozuk.")
        # Apple/Pillow sürümleri XMP'yi info ve EXIF'te farklı tipte döndürebilir.
        for packet in dict.fromkeys(packets):
            try:
                xml_oku(packet)
            except Exception:
                uyarilar.append("Bir XMP paketi ayrıştırılamadı.")
    return list(dict.fromkeys(bulgular)), list(dict.fromkeys(uyarilar))
