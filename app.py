import pandas as pd
import streamlit as st
from PIL import Image

from inceleme.analiz import analiz_et
from inceleme.dosya import DosyaHatasi, dogrula, kare_oku
from inceleme.yapay_zeka import KAPSAM


st.set_page_config(page_title="Görsel Doğrulama · YZM 320", page_icon="🔎", layout="wide",
                   initial_sidebar_state="collapsed", menu_items={})
st.html("""
<style>
.stMainBlockContainer {max-width:1140px; padding-top:3rem; padding-bottom:4rem}
h1 {letter-spacing:-.035em; line-height:1.1; max-width:880px; text-wrap:balance}
h2,h3 {letter-spacing:-.025em}
[data-testid="stHeader"] {display:none}
[data-testid="stFileUploaderDropzone"] {border:1px dashed #86a69d; border-radius:10px}
[data-testid="stFileUploaderDropzoneInstructions"] > * {display:none}
[data-testid="stFileUploaderDropzoneInstructions"]:after {content:"Görüntüyü buraya bırakın";font-size:.93rem}
[data-testid="stFileUploaderDropzone"] button {font-size:0}
[data-testid="stFileUploaderDropzone"] button:after {content:"Dosya seç";font-size:.88rem}
</style>
""")


def sifirla():
    for key in ("belge", "kare", "kare_no", "tur", "rapor", "dosya_hatasi"):
        st.session_state.pop(key, None)


def raporu_temizle():
    st.session_state.pop("rapor", None)


def onizleme(image):
    preview = image.copy()
    preview.thumbnail((900, 430), Image.Resampling.LANCZOS)
    st.image(preview, width="content")


def kopya_goster(result):
    st.subheader("Kopyala-yapıştır incelemesi")
    st.write("ORB aynı karede tekrarlanan yerel ayrıntıları arar. Uzak ve karşılıklı eşleşmeler, RANSAC ile ortak bir geometrik dönüşüme göre sınanır.")
    if result.hata:
        st.warning(result.hata)
        return
    marked, counts, key_count = result.deger
    if counts:
        st.write(f"**{len(counts)} şüpheli bölge çifti** · {sum(counts)} geometrik olarak tutarlı eşleşme")
        st.image(marked, caption="Aynı numaralı A ve B alanları eşleşiyor. Harfler kopyalamanın yönünü belirtmez.")
    elif key_count < 16:
        st.info("Geometrik karşılaştırma için yeterli ayırt edici nokta bulunamadı.")
    else:
        st.info("Bu karede ölçütleri karşılayan kopyala-yapıştır bölgesi bulunamadı.")
    st.caption(f"İncelenen ORB noktası: {key_count}. Doğal tekrarlar benzer iz verebilir. Küçük veya dokusuz kopyalar gözden kaçabilir.")


def modelleri_goster(results):
    st.subheader("Yapay üretim incelemesi")
    st.write("Her skor, ilgili modelin yapay üretim sınıfına verdiği değerdir. Yerel rötuş ve fotomontaj bu modellerin eğitim kapsamı dışındadır.")
    for col, (name, result) in zip(st.columns(2), results.items()):
        with col.container(border=True):
            st.markdown(f"**{name}**")
            st.write(KAPSAM[name])
            if result.hata:
                st.warning(result.hata)
            else:
                st.metric("Yapay üretim sınıf skoru", f"%{100*result.deger:.2f}".replace(".", ","))
    st.caption("Farklı üreticiler, sıkıştırma ve yeniden boyutlandırma sonuçları etkileyebilir.")


def etiketleri_goster(result):
    st.subheader("Orijinal dosyanın etiketleri")
    st.write("Dosyanın EXIF, XMP ve PNG metin alanlarında üretim aracı veya dijital kaynak türü bildirimi aranır.")
    if result.hata:
        st.warning(result.hata)
        return
    fields, notices = result.deger
    for notice in notices:
        st.warning(notice)
    if fields:
        for path, value in fields:
            with st.container(border=True):
                st.text(path)
                st.text(value)
    else:
        st.info("İncelenen alanlarda AI etiketi bulunamadı")
    st.caption("Etiketler silinebilir veya değiştirilebilir. Bu alanlar tek başına görselin kökenini doğrulamaz.")


def kisileri_goster(result):
    st.subheader("Kişi sayısı ve yaş tahminleri")
    if result.hata:
        st.warning(result.hata)
        return
    marked, people, warning = result.deger
    st.metric("Tespit edilen kişi", len(people))
    if warning:
        st.warning(warning)
    if people:
        st.image(marked, caption="Yeşil kutular kişileri, turuncu kutular eşleşen yüzleri gösterir.")
        rows = [{"Kişi": str(i), "Tahmini yaş": f"{p.yas} yaş" if p.yas is not None else "Tahmin edilemedi",
                 "Yüz incelemesi": p.neden or "Görünür yüz eşleşti."} for i, p in enumerate(people, 1)]
        st.table(pd.DataFrame(rows).set_index("Kişi"))
    else:
        st.info("Kişi tespit edilmedi. Yaş tahmini uygulanmadı.")
    st.caption("YOLOX-S kişi dedektörü vücudu arar. Yaş modeli 18–75 yaş aralığındaki yetişkin yüzleri için eğitilmiştir. Çocuklar için geçerli bir tahmin sunmaz.")


st.caption("YZM 320  /  Görüntü işleme laboratuvarı")
st.title("Görüntü İşleme ile Yaş Tahmini ve Görsel Doğrulama")
st.write("Bir görüntü yükleyerek kopyalanmış bölgeleri, yapay üretim izlerini ve fotoğraftaki kişileri inceleyin.")
st.divider()
controls, canvas = st.columns([1, 1.2], gap="large")
state = st.session_state
with controls:
    st.subheader("Görüntü yükleme")
    upload = st.file_uploader("Görüntü dosyası", label_visibility="collapsed", key="yukleme", on_change=sifirla)
    st.caption("JPEG / JPG, PNG, GIF · En fazla 25 MB ve 20 megapiksel")
    if upload is not None and "belge" not in state and "dosya_hatasi" not in state:
        try:
            state.belge = dogrula(upload.getvalue())
        except DosyaHatasi as exc:
            state.dosya_hatasi = str(exc)
    if "dosya_hatasi" in state:
        st.error(state.dosya_hatasi)
    doc = state.get("belge")
    frame = None
    if doc:
        n = 1
        if doc.kareler > 1:
            n = int(st.number_input("Analiz edilecek GIF karesi", min_value=1, max_value=doc.kareler,
                                    value=1, key="kare_no", on_change=raporu_temizle))
        try:
            if "kare" not in state or state.kare[0] != n:
                state.kare = (n, kare_oku(upload.getvalue(), n-1))
            frame = state.kare[1]
        except DosyaHatasi as exc:
            st.error(str(exc))
        kind = st.selectbox("Görüntü türü", ["Fotoğraf veya fotoğraf benzeri", "Belge, çizim veya grafik"],
                            key="tur", on_change=raporu_temizle, help="Yapay üretim modellerinin kapsamını belirler.")
    clicked = st.button("Analiz Et", type="primary", disabled=frame is None)
with canvas:
    st.subheader("Önizleme")
    if frame is None:
        st.info("Okunabilir bir görüntü yüklediğinizde önizleme burada görünür.")
    else:
        onizleme(frame)
        st.caption(f"{doc.bicim}  ·  {frame.width} × {frame.height} piksel  ·  Kare {n} / {doc.kareler}")

if clicked and frame is not None:
    with st.spinner("Görüntü yerel modellerle inceleniyor…"):
        state.rapor = analiz_et(frame, kind.startswith("Fotoğraf"))

if "rapor" in state and frame is not None:
    st.divider()
    st.header("Analiz sonuçları")
    tabs = st.tabs(["Kopyala-yapıştır", "Yapay üretim modelleri", "Dosya etiketleri", "Kişiler ve yaş"])
    with tabs[0]:
        kopya_goster(state.rapor["kopya"])
    with tabs[1]:
        modelleri_goster(state.rapor["modeller"])
    with tabs[2]:
        etiketleri_goster(doc.etiketler)
    with tabs[3]:
        kisileri_goster(state.rapor["kisiler"])
