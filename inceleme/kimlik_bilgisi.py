import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal

from .sonuc import AnalizHatasi


GUVEN_DIZINI = Path(__file__).resolve().parent.parent / "c2pa_trust"
IPTC_KAYNAK_YOLU = "cv.iptc.org/newscodes/digitalsourcetype/"
YAPAY_URETIM_TURLERI = {"trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia"}
JPEG_BAGLAMA_KODLARI = {"assertion.dataHash.match", "assertion.boxesHash.match"}


@dataclass(frozen=True)
class KimlikBilgisi:
    durum: Literal["yok", "dogrulandi", "dogrulanamadi"]
    nedenler: tuple[str, ...] = ()
    bildirimler: tuple[str, ...] = ()


def yerel_ayarlar():
    ayarlar = {
        "core": {"allowed_network_hosts": [], "decode_identity_assertions": False},
        "verify": {
            "verify_after_reading": True,
            "verify_trust": True,
            "verify_timestamp_trust": True,
            "remote_manifest_fetch": False,
            "ocsp_fetch": False,
        },
    }
    anchors = []
    for ad, tur in (("C2PA-TRUST-LIST.pem", "manifest"), ("C2PA-TSA-TRUST-LIST.pem", "tsa")):
        yol = GUVEN_DIZINI / ad
        if yol.is_file():
            anchors.append({"trust_kind": tur, "trust_anchors": yol.read_text(encoding="utf-8")})
    if anchors:
        ayarlar["trust"] = {"anchors": anchors}
    return ayarlar


def _uretim_turu(kaynak):
    if not isinstance(kaynak, str):
        return None
    # IPTC kaynak türü URI'si bir tanımlayıcıdır; ağ isteği yapılmaz.
    sema, ayirici, kimlik = kaynak.partition("://")
    if not ayirici or sema not in {"http", "https"} or not kimlik.startswith(IPTC_KAYNAK_YOLU):
        return None
    tur = kimlik.removeprefix(IPTC_KAYNAK_YOLU)
    return tur if tur in YAPAY_URETIM_TURLERI else None


def uretim_bildirimleri(manifest):
    turler = []
    for assertion in manifest.get("assertions", []):
        if assertion.get("label") not in {"c2pa.actions", "c2pa.actions.v2"}:
            continue
        data = assertion.get("data")
        if not isinstance(data, dict) or not isinstance(data.get("actions"), list):
            continue
        for action in data["actions"]:
            if isinstance(action, dict) and (tur := _uretim_turu(action.get("digitalSourceType"))):
                turler.append(tur)
    return tuple(dict.fromkeys(turler))


def raporu_oku(rapor):
    manifest = rapor.get("manifests", {}).get(rapor.get("active_manifest"))
    if not manifest:
        return KimlikBilgisi("dogrulanamadi", ("Etkin C2PA manifesti okunamadı.",))
    bildirimler = uretim_bildirimleri(manifest)
    aktif = rapor.get("validation_results", {}).get("activeManifest", {})
    basarilar = {sonuc["code"] for sonuc in aktif.get("success", [])}
    nedenler = [sonuc["code"] for sonuc in aktif.get("failure", [])]
    if "claimSignature.validated" not in basarilar:
        nedenler.append("Manifest imzası doğrulanamadı.")
    if not basarilar & JPEG_BAGLAMA_KODLARI:
        nedenler.append("Manifestin bu JPEG ile bütünlük bağı doğrulanamadı.")
    if rapor.get("validation_state") != "Trusted" or "signingCredential.trusted" not in basarilar:
        nedenler.append("Kayıt yerel güven listeleriyle güvenilir olarak doğrulanamadı.")
    if nedenler:
        return KimlikBilgisi("dogrulanamadi", tuple(dict.fromkeys(nedenler)), bildirimler)
    return KimlikBilgisi("dogrulandi", bildirimler=bildirimler)


def jpeg_incele(data):
    try:
        from c2pa import C2paError, Context, Reader
    except (ImportError, OSError) as exc:
        raise AnalizHatasi("C2PA kütüphanesi yüklenemedi. README’deki kurulum adımlarını uygulayın.") from exc

    try:
        with (
            BytesIO(data) as stream,
            Context.from_dict(yerel_ayarlar()) as context,
            Reader("image/jpeg", stream, context=context) as reader,
        ):
            if not reader.is_embedded():
                return KimlikBilgisi("dogrulanamadi", ("Kayıt dosyada gömülü değil. Uzak manifest indirilmedi.",))
            return raporu_oku(json.loads(reader.json()))
    except C2paError.ManifestNotFound:
        return KimlikBilgisi("yok")
    except C2paError.RemoteManifest:
        return KimlikBilgisi("dogrulanamadi", ("Kayıt dosyada gömülü değil. Uzak manifest indirilmedi.",))
    except C2paError as exc:
        return KimlikBilgisi("dogrulanamadi", (str(exc),))
