from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from inceleme.analiz import analiz_et
from inceleme.dosya import DosyaHatasi, dogrula, kare_oku
from inceleme.yapay_zeka import KAPSAM


st.set_page_config(page_title="Görsel Doğrulama · YZM 320", page_icon="🔎", layout="wide",
                   initial_sidebar_state="collapsed", menu_items={})
st.html(Path(__file__).with_name("arayuz.css"))


def sifirla():
    for key in ("belge", "kare", "kare_no", "tur", "rapor", "dosya_hatasi"):
        st.session_state.pop(key, None)


def raporu_temizle():
    st.session_state.pop("rapor", None)


def onizleme(image):
    preview = image.copy()
    preview.thumbnail((900, 430), Image.Resampling.LANCZOS)
    st.image(preview, width="content")


def kopya_goster(result, frame):
    st.subheader("Kopyala-yapıştır incelemesi")
    st.write("ORB aynı karede tekrarlanan yerel ayrıntıları arar. Uzak ve karşılıklı eşleşmeler, RANSAC ile ortak bir geometrik dönüşüme göre sınanır.")
    if result.hata:
        st.warning(f"Analiz tamamlanamadı. {result.hata}")
        return
    report = result.deger
    rows = report["rows"]
    st.caption(f"ORB + RANSAC · {report['key_count']} ORB noktası")
    if report["key_count"] < 16:
        st.info("Yetersiz görüntü özelliği nedeniyle değerlendirilemedi")
        return
    if rows:
        st.warning("Kopyala-yapıştır şüphesi tespit edildi")
    else:
        st.info("Şüpheli bölge bulunamadı")
    percent = 100 * report["pixels"] / report["total"]
    area, pairs, matches = st.columns(3)
    area.metric("Tahmini şüpheli alan", f"%{percent:.2f}")
    pairs.metric("Şüpheli bölge çifti", len(rows))
    matches.metric("Doğrulanan eşleşme", report["matches"])
    st.progress(percent / 100)
    st.caption(f"{report['total']} pikselin {report['pixels']} tanesi işaretlendi. "
               f"İşaretlenmeyen alan %{100-percent:.2f}. Yüzde, maskenin kapladığı alanı gösterir. "
               "Sahtecilik olasılığını ölçmez ve kalan alanın özgünlüğünü doğrulamaz.")
    original, marked = st.columns(2)
    original.image(frame, caption="Orijinal kare")
    marked.image(report["marked"], caption="Eşleşen A/B bölgeleri")
    with st.expander("Şüpheli alan maskesi"):
        st.image(report["mask"], caption="Beyaz pikseller eşleşmenin iki ucunu kapsar.", clamp=True)
    if rows:
        st.dataframe(rows, hide_index=True)
    st.caption("A/B sırası kopyalama yönünü göstermez. Doğal tekrarlar yanlış alarm üretebilir.")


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


def content_credentials_goster(result):
    st.subheader("Content Credentials")
    if result is None:
        st.info("Content Credentials incelemesi JPEG dosyaları için kullanılabilir.")
        return
    if result.hata:
        st.warning(result.hata)
        return
    kayit = result.deger
    if kayit.durum == "yok":
        st.info("Kayıt bulunamadı")
        return
    if kayit.durum == "dogrulandi":
        st.success("Kayıt doğrulandı. İmza ve dosya bütünlüğü geçerli.")
        if kayit.bildirimler:
            st.write("Doğrulanmış kayıtta yapay üretim bildirimi var.")
    else:
        st.warning("Kayıt doğrulanamadı.")
        for neden in kayit.nedenler:
            st.text(neden)
        if kayit.bildirimler:
            st.write("Kayıtta doğrulanmamış yapay üretim bildirimi var.")
    for bildirim in kayit.bildirimler:
        st.text(bildirim)


def etiketleri_goster(result, dosya_adi_ipucu):
    st.subheader("Orijinal dosyanın etiketleri")
    st.write("Dosyanın EXIF, XMP ve PNG metin alanlarında üretim aracı veya dijital kaynak türü bildirimi aranır.")
    if result.hata:
        st.warning(result.hata)
    else:
        fields, notices = result.deger
        for notice in notices:
            st.warning(notice)
        for path, value in fields:
            with st.container(border=True):
                st.text(path)
                st.text(value)
        if not fields:
            st.info("İncelenen alanlarda AI etiketi bulunamadı")
    if dosya_adi_ipucu:
        st.subheader("Diğer ipuçları")
        with st.container(border=True):
            st.markdown("**Dosya adı ipucu**")
            st.text(dosya_adi_ipucu)
    st.caption("Etiketler ve dosya adları değiştirilebilir. Bulgular görselin kökenini tek başına doğrulamaz.")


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


st.html("""
<section class="giris" aria-labelledby="giris-basligi">
    <div class="giris-metni">
        <p class="giris-ders">YZM 320 <span aria-hidden="true">·</span> Görüntü İşleme Laboratuvarı</p>
        <h1 id="giris-basligi">Görüntü İşleme ile <span>Görsel Doğrulama</span></h1>
        <p class="giris-aciklama">Bir görüntü yükleyin. Kopyalanmış bölgeleri, yapay üretim izlerini ve fotoğraftaki kişilerin yaş tahminlerini inceleyin.</p>
        <a class="giris-dugmesi" href="#goruntu-yukleme">
            Görüntü Yükle <span aria-hidden="true">↓</span>
        </a>
    </div>
    <div class="giris-gorseli">
        <div class="yuz-cizimi">
            <img src="./app/static/yuz-silueti.webp" width="880" height="880" fetchpriority="high"
                 alt="Turkuaz ızgara çizgileriyle çizilmiş, pembe vurgu noktaları olan insan yüzü">
            <div class="yuz-taramasi" aria-hidden="true">
                <span class="tarama-noktasi" style="--x: 37.5%; --y: 39.5"></span>
                <span class="tarama-noktasi" style="--x: 62.5%; --y: 39.5"></span>
                <span class="tarama-noktasi" style="--x: 50%; --y: 54"></span>
                <span class="tarama-noktasi" style="--x: 50%; --y: 77.5"></span>
            </div>
        </div>
    </div>
</section>
""")
controls, canvas = st.columns([1, 1.2], gap="large")
state = st.session_state
with controls, st.container(key="yukleme-paneli", border=True):
    st.subheader("Görüntü yükleme", anchor="goruntu-yukleme")
    upload = st.file_uploader("Görüntü dosyası", label_visibility="collapsed", key="yukleme", on_change=sifirla)
    st.caption("JPEG / JPG, PNG, GIF · En fazla 25 MB ve 20 megapiksel")
    if upload is not None and "belge" not in state and "dosya_hatasi" not in state:
        try:
            state.belge = dogrula(upload.getvalue(), upload.name)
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
with canvas, st.container(key="onizleme-paneli", border=True):
    st.subheader("Önizleme")
    if frame is None:
        st.info("Okunabilir bir görüntü yüklediğinizde önizleme burada görünür.")
    else:
        onizleme(frame)
        st.caption(f"{doc.bicim}  ·  {frame.width} × {frame.height} piksel  ·  Kare {n} / {doc.kareler}")

if clicked and frame is not None:
    with st.spinner("Analiz ediliyor…"):
        state.rapor = analiz_et(frame, kind.startswith("Fotoğraf"))

if "rapor" in state and frame is not None:
    with st.container(key="sonuclar-paneli", border=True):
        st.header("Analiz sonuçları")
        tabs = st.tabs(["Kopyala-yapıştır", "Yapay üretim modelleri", "Dosya etiketleri", "Kişiler ve yaş"])
        with tabs[0]:
            kopya_goster(state.rapor["kopya"], frame)
        with tabs[1]:
            modelleri_goster(state.rapor["modeller"])
        with tabs[2]:
            content_credentials_goster(doc.content_credentials)
            etiketleri_goster(doc.etiketler, doc.dosya_adi_ipucu)
        with tabs[3]:
            kisileri_goster(state.rapor["kisiler"])
