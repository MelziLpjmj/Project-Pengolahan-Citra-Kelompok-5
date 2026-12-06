
import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from PIL import Image
from io import BytesIO


# =========================================================
# 1. KONFIGURASI APLIKASI
# =========================================================

st.set_page_config(
    page_title="Sistem Pengolahan Citra Digital",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. FUNGSI NAVIGASI
# =========================================================

def pindah_menu(nama_menu):
    st.session_state["menu_utama"] = nama_menu


# =========================================================
# 3. DESAIN TAMPILAN
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f8fc;
}

.block-container {
    max-width: 100%;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

/* HEADER */

.header-container {
    background: linear-gradient(
        120deg,
        #063b78 0%,
        #0878c9 55%,
        #38a6e8 100%
    );
    padding: 30px 35px;
    border-radius: 14px;
    color: white;
    margin-bottom: 22px;
    box-shadow: 0 4px 12px rgba(0, 60, 120, 0.15);
}

.header-container h1 {
    color: white;
    font-size: 29px;
    font-weight: 700;
    margin: 0;
}

.header-container p {
    color: #e5f3ff;
    font-size: 14px;
    margin-top: 8px;
    margin-bottom: 0;
}

/* MENU NAVIGASI */

div[role="radiogroup"] {
    gap: 8px;
    flex-wrap: wrap;
}

div[role="radiogroup"] label {
    background-color: white;
    border: 1px solid #d8e3ef;
    border-radius: 8px;
    padding: 10px 16px;
    margin: 0;
    transition: all 0.2s ease;
}

div[role="radiogroup"] label:hover {
    border-color: #0878c9;
    background-color: #eaf5ff;
}

div[role="radiogroup"] label > div:first-child {
    display: none;
}

div[role="radiogroup"] label p {
    font-size: 13px;
    font-weight: 600;
    color: #23415e;
    margin: 0;
}

div[role="radiogroup"] label:has(input:checked) {
    background: #0878c9;
    border-color: #0878c9;
}

div[role="radiogroup"] label:has(input:checked) p {
    color: white;
}

/* KARTU FITUR */

.info-box {
    background: white;
    border: 1px solid #e1eaf3;
    padding: 18px;
    border-radius: 10px;
    margin-bottom: 15px;
    min-height: 145px;
}

.info-box h3 {
    color: #123e68;
    font-size: 17px;
    margin-bottom: 8px;
}

.info-box p {
    color: #64748b;
    font-size: 13px;
    margin-bottom: 10px;
}

/* TOMBOL */

div.stButton > button {
    background-color: #0878c9;
    color: white;
    border: 1px solid #0878c9;
    border-radius: 7px;
    font-weight: 600;
    font-size: 13px;
    transition: all 0.2s ease;
}

div.stButton > button:hover {
    background-color: #063b78;
    color: white;
    border-color: #063b78;
}

/* JUDUL BAGIAN */

.section-title {
    color: #123e68;
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 15px;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #8292a5;
    font-size: 12px;
    padding: 18px 0 5px 0;
}

/* AREA GRAFIK */

div[data-testid="stImage"] img {
    max-width: 100%;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. HEADER APLIKASI
# =========================================================

st.markdown("""
<div class="header-container">
    <h1>SISTEM PENGOLAHAN CITRA DIGITAL</h1>
    <p>
        Analisis citra menggunakan segmentasi Otsu
        dan ekstraksi fitur warna RGB
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 5. MENU UTAMA
# =========================================================

menu = [
    "Beranda",
    "Input Citra",
    "Preprocessing",
    "Histogram",
    "Segmentasi Otsu",
    "Ekstraksi RGB",
    "Hasil Analisis"
]

if "menu_utama" not in st.session_state:
    st.session_state["menu_utama"] = "Beranda"

pilihan_menu = st.radio(
    "Menu Utama",
    menu,
    horizontal=True,
    label_visibility="collapsed",
    key="menu_utama"
)

st.write("")


# =========================================================
# 6. SIDEBAR INPUT GAMBAR
# =========================================================

with st.sidebar:

    st.markdown("## Pengaturan Citra")
    st.caption("Masukkan gambar yang ingin dianalisis.")

    uploaded_file = st.file_uploader(
        "Upload gambar",
        type=["jpg", "jpeg", "png"],
        key="upload_gambar"
    )

    st.divider()

    st.markdown("### Pengaturan Segmentasi")

    polarity = st.radio(
        "Area objek pada mask:",
        ["Area terang", "Area gelap"],
        help=(
            "Pilih berdasarkan tampilan mask. "
            "Area putih akan dihitung sebagai objek."
        )
    )

    st.caption(
        "Area putih pada mask merupakan "
        "area yang akan dianalisis."
    )


# =========================================================
# 7. MEMPROSES GAMBAR
# =========================================================

image_rgb = None
gray = None
blur = None
threshold = None
mask = None
object_mask = None
segmented = None
object_pixels = None
mean_rgb = None
object_percentage = 0
jumlah_pixel_objek = 0

if uploaded_file is not None:

    try:

        image = Image.open(
            BytesIO(uploaded_file.getvalue())
        ).convert("RGB")

        image_rgb = np.array(image)

        image_bgr = cv2.cvtColor(
            image_rgb,
            cv2.COLOR_RGB2BGR
        )

        # GRAYSCALE

        gray = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2GRAY
        )

        # GAUSSIAN BLUR

        blur = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        # OTSU THRESHOLDING

        threshold, mask = cv2.threshold(
            blur,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # MENENTUKAN AREA OBJEK

        if polarity == "Area gelap":

            object_mask = cv2.bitwise_not(mask)

        else:

            object_mask = mask

        # HASIL SEGMENTASI

        segmented = cv2.bitwise_and(
            image_rgb,
            image_rgb,
            mask=object_mask
        )

        # EKSTRAKSI PIXEL OBJEK

        object_pixels = image_rgb[object_mask > 0]

        if object_pixels.size > 0:

            mean_rgb = np.mean(
                object_pixels,
                axis=0
            )

            jumlah_pixel_objek = len(object_pixels)

            object_percentage = (
                jumlah_pixel_objek / object_mask.size
            ) * 100

    except Exception as e:

        st.error(
            f"Gagal membaca atau memproses gambar: {e}"
        )


# =========================================================
# 8. HALAMAN BERANDA
# =========================================================

if pilihan_menu == "Beranda":

    st.markdown(
        '<div class="section-title">Selamat Datang</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Aplikasi ini digunakan untuk melakukan "
        "pengolahan dan analisis citra digital "
        "menggunakan metode segmentasi Otsu "
        "dan ekstraksi fitur warna RGB."
    )

    st.write("### Fitur Utama")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="info-box">
            <h3>Input Citra</h3>
            <p>
                Memasukkan gambar dari perangkat
                untuk dianalisis.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Input Citra",
            key="btn_input",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Input Citra",)
        )

    with col2:

        st.markdown("""
        <div class="info-box">
            <h3>Preprocessing</h3>
            <p>
                Mengubah citra menjadi grayscale
                dan Gaussian Blur.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Preprocessing",
            key="btn_preprocessing",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Preprocessing",)
        )

    with col3:

        st.markdown("""
        <div class="info-box">
            <h3>Histogram</h3>
            <p>
                Menampilkan distribusi intensitas
                piksel citra.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Histogram",
            key="btn_histogram",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Histogram",)
        )

    col4, col5, col6 = st.columns(3)

    with col4:

        st.markdown("""
        <div class="info-box">
            <h3>Segmentasi Otsu</h3>
            <p>
                Memisahkan kelompok piksel
                berdasarkan intensitas.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Segmentasi Otsu",
            key="btn_otsu",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Segmentasi Otsu",)
        )

    with col5:

        st.markdown("""
        <div class="info-box">
            <h3>Ekstraksi RGB</h3>
            <p>
                Menghitung karakteristik warna
                merah, hijau, dan biru.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Ekstraksi RGB",
            key="btn_rgb",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Ekstraksi RGB",)
        )

    with col6:

        st.markdown("""
        <div class="info-box">
            <h3>Hasil Analisis</h3>
            <p>
                Menampilkan ringkasan hasil
                pengolahan citra.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Hasil Analisis",
            key="btn_hasil",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Hasil Analisis",)
        )

    st.divider()

    if uploaded_file is not None and image_rgb is not None:

        st.success("Gambar berhasil dimasukkan.")

        st.image(
            image_rgb,
            caption="Gambar yang akan dianalisis",
            use_container_width=True
        )

    else:

        st.info(
            "Silakan upload gambar melalui bagian "
            "Pengaturan Citra di sebelah kiri."
        )


# =========================================================
# 9. HALAMAN INPUT CITRA
# =========================================================

elif pilihan_menu == "Input Citra":

    st.markdown(
        '<div class="section-title">Input Citra</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Masukkan gambar yang ingin diproses. "
        "Aplikasi mendukung format JPG, JPEG, dan PNG."
    )

    if image_rgb is not None:

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                image_rgb,
                caption="Gambar Asli",
                use_container_width=True
            )

        with col2:

            st.markdown("#### Informasi Gambar")

            st.write(f"Nama file: {uploaded_file.name}")
            st.write(f"Lebar: {image_rgb.shape[1]} piksel")
            st.write(f"Tinggi: {image_rgb.shape[0]} piksel")
            st.write(f"Jumlah kanal warna: {image_rgb.shape[2]}")

            st.success("Gambar berhasil dibaca.")

    else:

        st.warning(
            "Belum ada gambar. Upload gambar melalui sidebar."
        )


# =========================================================
# 10. HALAMAN PREPROCESSING
# =========================================================

elif pilihan_menu == "Preprocessing":

    st.markdown(
        '<div class="section-title">Preprocessing Citra</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Tahap preprocessing digunakan untuk "
        "mempersiapkan citra sebelum dilakukan segmentasi."
    )

    if image_rgb is not None:

        col1, col2, col3 = st.columns(3)

        with col1:

            st.image(
                image_rgb,
                caption="Citra Asli",
                use_container_width=True
            )

        with col2:

            st.image(
                gray,
                caption="Citra Grayscale",
                use_container_width=True
            )

        with col3:

            st.image(
                blur,
                caption="Gaussian Blur",
                use_container_width=True
            )

        st.divider()

        st.markdown("#### Penjelasan Tahapan")

        st.write(
            "**1. Citra Asli:** gambar yang dimasukkan ke aplikasi."
        )

        st.write(
            "**2. Grayscale:** mengubah citra RGB menjadi "
            "citra keabuan."
        )

        st.write(
            "**3. Gaussian Blur:** mengurangi gangguan atau "
            "noise sebelum proses segmentasi."
        )

    else:

        st.warning("Upload gambar terlebih dahulu.")


# =========================================================
# 11. HALAMAN HISTOGRAM
# =========================================================

elif pilihan_menu == "Histogram":

    st.markdown(
        '<div class="section-title">Histogram Citra</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Histogram menunjukkan distribusi frekuensi "
        "intensitas piksel pada citra grayscale."
    )

    if image_rgb is not None and gray is not None:

        # MENGHITUNG FREKUENSI INTENSITAS

        histogram = np.bincount(
            gray.ravel(),
            minlength=256
        )

        intensitas = np.arange(256)

        total_pixel = gray.size

        intensitas_min = int(np.min(gray))

        intensitas_max = int(np.max(gray))

        intensitas_rata = float(np.mean(gray))

        st.markdown("#### Distribusi Intensitas Piksel")

        # MEMBUAT GRAFIK LEBAR DAN TINGGI

        fig, ax = plt.subplots(
            figsize=(20, 11),
            dpi=180
        )

        fig.patch.set_facecolor("white")

        ax.set_facecolor("white")

        # DIAGRAM BATANG HISTOGRAM

        ax.bar(
            intensitas,
            histogram,
            width=0.95,
            color="#0878c9",
            edgecolor="#063b78",
            linewidth=0.25
        )

        # SKALA LOGARITMIK
        # MEMPERJELAS BATANG DENGAN FREKUENSI KECIL

        ax.set_yscale("log")

        # GARIS RATA-RATA INTENSITAS

        ax.axvline(
            intensitas_rata,
            color="red",
            linewidth=3,
            linestyle="--",
            label=f"Rata-rata: {intensitas_rata:.2f}"
        )

        # JUDUL GRAFIK

        ax.set_title(
            "Histogram Intensitas Grayscale",
            fontsize=25,
            fontweight="bold",
            pad=25,
            color="#123e68"
        )

        # LABEL SUMBU X

        ax.set_xlabel(
            "Intensitas Piksel (0–255)",
            fontsize=19,
            fontweight="bold",
            labelpad=15
        )

        # LABEL SUMBU Y

        ax.set_ylabel(
            "Jumlah Piksel (Skala Logaritmik)",
            fontsize=19,
            fontweight="bold",
            labelpad=15
        )

        ax.set_xlim(-1, 256)

        # TAMPILAN ANGKA SUMBU X

        ax.set_xticks(
            np.arange(0, 256, 16)
        )

        ax.tick_params(
            axis="both",
            labelsize=15,
            length=8,
            width=1.5
        )

        # FORMAT JUMLAH PIXEL

        ax.yaxis.set_major_formatter(
            FuncFormatter(
                lambda x, pos: f"{x:,.0f}"
            )
        )

        # GRID GRAFIK

        ax.grid(
            axis="y",
            alpha=0.35,
            linestyle="--",
            linewidth=1
        )

        ax.set_axisbelow(True)

        # LEGENDA

        ax.legend(
            fontsize=16,
            loc="upper left"
        )

        # MENGATUR JARAK GRAFIK

        fig.tight_layout()

        # MENAMPILKAN GRAFIK MEMENUHI HALAMAN

        st.pyplot(
            fig,
            use_container_width=True,
            clear_figure=True
        )

        plt.close(fig)

        st.caption(
            "Catatan: Sumbu vertikal menggunakan skala logaritmik "
            "agar distribusi piksel dengan frekuensi berbeda "
            "tetap dapat terlihat. Angka pada sumbu vertikal "
            "tetap menunjukkan jumlah piksel sebenarnya."
        )

        st.divider()

        # INFORMASI HISTOGRAM

        st.markdown("#### Informasi Histogram")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Jumlah Piksel",
                f"{total_pixel:,}"
            )

        with col2:

            st.metric(
                "Intensitas Terendah",
                intensitas_min
            )

        with col3:

            st.metric(
                "Intensitas Tertinggi",
                intensitas_max
            )

        st.metric(
            "Rata-rata Intensitas Grayscale",
            f"{intensitas_rata:.2f}"
        )

    else:

        st.warning("Upload gambar terlebih dahulu.")


# =========================================================
# 12. HALAMAN SEGMENTASI OTSU
# =========================================================

elif pilihan_menu == "Segmentasi Otsu":

    st.markdown(
        '<div class="section-title">Segmentasi Otsu</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Metode Otsu digunakan untuk menentukan nilai "
        "ambang batas (threshold) secara otomatis "
        "berdasarkan histogram citra grayscale."
    )

    if image_rgb is not None:

        st.metric(
            "Nilai Threshold Otsu",
            f"{threshold:.0f}"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                object_mask,
                caption="Mask Segmentasi",
                use_container_width=True
            )

        with col2:

            st.image(
                segmented,
                caption="Hasil Segmentasi",
                use_container_width=True
            )

        st.divider()

        st.markdown("#### Informasi Segmentasi")

        st.write(f"Nilai threshold: {threshold:.0f}")

        st.write(
            f"Area piksel terpilih: {jumlah_pixel_objek:,}"
        )

        st.write(
            f"Persentase area terpilih: {object_percentage:.2f}%"
        )

    else:

        st.warning("Upload gambar terlebih dahulu.")


# =========================================================
# 13. HALAMAN EKSTRAKSI RGB
# =========================================================

elif pilihan_menu == "Ekstraksi RGB":

    st.markdown(
        '<div class="section-title">Ekstraksi Fitur Warna RGB</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Ekstraksi RGB digunakan untuk menghitung "
        "nilai rata-rata warna merah, hijau, dan biru "
        "pada piksel yang terpilih oleh mask segmentasi."
    )

    if image_rgb is not None:

        if mean_rgb is not None:

            red = float(mean_rgb[0])

            green = float(mean_rgb[1])

            blue = float(mean_rgb[2])

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Red (R)",
                    f"{red:.2f}"
                )

            with col2:

                st.metric(
                    "Green (G)",
                    f"{green:.2f}"
                )

            with col3:

                st.metric(
                    "Blue (B)",
                    f"{blue:.2f}"
                )

            st.divider()

            st.markdown("#### Tabel Hasil Ekstraksi")

            h1, h2 = st.columns(2)

            with h1:
                st.markdown("**Fitur Warna**")

            with h2:
                st.markdown("**Nilai Rata-rata**")

            st.divider()

            for nama, nilai in [
                ("Red (R)", red),
                ("Green (G)", green),
                ("Blue (B)", blue)
            ]:

                c1, c2 = st.columns(2)

                with c1:
                    st.write(nama)

                with c2:
                    st.write(f"{nilai:.2f}")

            st.divider()

            st.write(
                f"Jumlah piksel yang dianalisis: "
                f"{jumlah_pixel_objek:,}"
            )

        else:

            st.warning(
                "Tidak ada piksel yang terpilih. "
                "Ubah pengaturan area objek pada sidebar."
            )

    else:

        st.warning("Upload gambar terlebih dahulu.")


# =========================================================
# 14. HALAMAN HASIL ANALISIS
# =========================================================

elif pilihan_menu == "Hasil Analisis":

    st.markdown(
        '<div class="section-title">Hasil Analisis Citra</div>',
        unsafe_allow_html=True
    )

    if image_rgb is not None:

        st.markdown("#### Ringkasan Pengolahan Citra")

        if mean_rgb is not None:

            red = float(mean_rgb[0])

            green = float(mean_rgb[1])

            blue = float(mean_rgb[2])

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Threshold Otsu",
                    f"{threshold:.0f}"
                )

            with col2:

                st.metric(
                    "Jumlah Piksel Terpilih",
                    f"{jumlah_pixel_objek:,}"
                )

            with col3:

                st.metric(
                    "Area Terpilih",
                    f"{object_percentage:.2f}%"
                )

            st.divider()

            st.markdown("#### Hasil Fitur Warna")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Red (R)",
                    f"{red:.2f}"
                )

            with col2:

                st.metric(
                    "Green (G)",
                    f"{green:.2f}"
                )

            with col3:

                st.metric(
                    "Blue (B)",
                    f"{blue:.2f}"
                )

            st.divider()

            st.markdown("#### Visualisasi Hasil")

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    image_rgb,
                    caption="Citra Asli",
                    use_container_width=True
                )

            with col2:

                st.image(
                    segmented,
                    caption="Hasil Segmentasi",
                    use_container_width=True
                )

        else:

            st.warning(
                "Belum ada piksel objek yang dapat dianalisis. "
                "Silakan periksa pengaturan area objek."
            )

    else:

        st.warning("Upload gambar terlebih dahulu.")


# =========================================================
# 15. FOOTER
# =========================================================

st.divider()

st.markdown("""
<div class="footer">
    SISTEM PENGOLAHAN CITRA DIGITAL
    <br>
    Segmentasi Otsu dan Ekstraksi Fitur Warna RGB
</div>
""", unsafe_allow_html=True)

import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from PIL import Image
from io import BytesIO


# =========================================================
# 1. KONFIGURASI APLIKASI
# =========================================================

st.set_page_config(
    page_title="Sistem Pengolahan Citra Digital",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. FUNGSI NAVIGASI
# =========================================================

def pindah_menu(nama_menu):
    st.session_state["menu_utama"] = nama_menu


# =========================================================
# 3. DESAIN TAMPILAN
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f8fc;
}

.block-container {
    max-width: 100%;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

/* HEADER */

.header-container {
    background: linear-gradient(
        120deg,
        #063b78 0%,
        #0878c9 55%,
        #38a6e8 100%
    );
    padding: 30px 35px;
    border-radius: 14px;
    color: white;
    margin-bottom: 22px;
    box-shadow: 0 4px 12px rgba(0, 60, 120, 0.15);
}

.header-container h1 {
    color: white;
    font-size: 29px;
    font-weight: 700;
    margin: 0;
}

.header-container p {
    color: #e5f3ff;
    font-size: 14px;
    margin-top: 8px;
    margin-bottom: 0;
}

/* MENU NAVIGASI */

div[role="radiogroup"] {
    gap: 8px;
    flex-wrap: wrap;
}

div[role="radiogroup"] label {
    background-color: white;
    border: 1px solid #d8e3ef;
    border-radius: 8px;
    padding: 10px 16px;
    margin: 0;
    transition: all 0.2s ease;
}

div[role="radiogroup"] label:hover {
    border-color: #0878c9;
    background-color: #eaf5ff;
}

div[role="radiogroup"] label > div:first-child {
    display: none;
}

div[role="radiogroup"] label p {
    font-size: 13px;
    font-weight: 600;
    color: #23415e;
    margin: 0;
}

div[role="radiogroup"] label:has(input:checked) {
    background: #0878c9;
    border-color: #0878c9;
}

div[role="radiogroup"] label:has(input:checked) p {
    color: white;
}

/* KARTU FITUR */

.info-box {
    background: white;
    border: 1px solid #e1eaf3;
    padding: 18px;
    border-radius: 10px;
    margin-bottom: 15px;
    min-height: 145px;
}

.info-box h3 {
    color: #123e68;
    font-size: 17px;
    margin-bottom: 8px;
}

.info-box p {
    color: #64748b;
    font-size: 13px;
    margin-bottom: 10px;
}

/* TOMBOL */

div.stButton > button {
    background-color: #0878c9;
    color: white;
    border: 1px solid #0878c9;
    border-radius: 7px;
    font-weight: 600;
    font-size: 13px;
    transition: all 0.2s ease;
}

div.stButton > button:hover {
    background-color: #063b78;
    color: white;
    border-color: #063b78;
}

/* JUDUL BAGIAN */

.section-title {
    color: #123e68;
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 15px;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #8292a5;
    font-size: 12px;
    padding: 18px 0 5px 0;
}

/* AREA GRAFIK */

div[data-testid="stImage"] img {
    max-width: 100%;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. HEADER APLIKASI
# =========================================================

st.markdown("""
<div class="header-container">
    <h1>SISTEM PENGOLAHAN CITRA DIGITAL</h1>
    <p>
        Analisis citra menggunakan segmentasi Otsu
        dan ekstraksi fitur warna RGB
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 5. MENU UTAMA
# =========================================================

menu = [
    "Beranda",
    "Input Citra",
    "Preprocessing",
    "Histogram",
    "Segmentasi Otsu",
    "Ekstraksi RGB",
    "Hasil Analisis"
]

if "menu_utama" not in st.session_state:
    st.session_state["menu_utama"] = "Beranda"

pilihan_menu = st.radio(
    "Menu Utama",
    menu,
    horizontal=True,
    label_visibility="collapsed",
    key="menu_utama"
)

st.write("")


# =========================================================
# 6. SIDEBAR INPUT GAMBAR
# =========================================================

with st.sidebar:

    st.markdown("## Pengaturan Citra")
    st.caption("Masukkan gambar yang ingin dianalisis.")

    uploaded_file = st.file_uploader(
        "Upload gambar",
        type=["jpg", "jpeg", "png"],
        key="upload_gambar"
    )

    st.divider()

    st.markdown("### Pengaturan Segmentasi")

    polarity = st.radio(
        "Area objek pada mask:",
        ["Area terang", "Area gelap"],
        help=(
            "Pilih berdasarkan tampilan mask. "
            "Area putih akan dihitung sebagai objek."
        )
    )

    st.caption(
        "Area putih pada mask merupakan "
        "area yang akan dianalisis."
    )


# =========================================================
# 7. MEMPROSES GAMBAR
# =========================================================

image_rgb = None
gray = None
blur = None
threshold = None
mask = None
object_mask = None
segmented = None
object_pixels = None
mean_rgb = None
object_percentage = 0
jumlah_pixel_objek = 0

if uploaded_file is not None:

    try:

        image = Image.open(
            BytesIO(uploaded_file.getvalue())
        ).convert("RGB")

        image_rgb = np.array(image)

        image_bgr = cv2.cvtColor(
            image_rgb,
            cv2.COLOR_RGB2BGR
        )

        # GRAYSCALE

        gray = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2GRAY
        )

        # GAUSSIAN BLUR

        blur = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        # OTSU THRESHOLDING

        threshold, mask = cv2.threshold(
            blur,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # MENENTUKAN AREA OBJEK

        if polarity == "Area gelap":

            object_mask = cv2.bitwise_not(mask)

        else:

            object_mask = mask

        # HASIL SEGMENTASI

        segmented = cv2.bitwise_and(
            image_rgb,
            image_rgb,
            mask=object_mask
        )

        # EKSTRAKSI PIXEL OBJEK

        object_pixels = image_rgb[object_mask > 0]

        if object_pixels.size > 0:

            mean_rgb = np.mean(
                object_pixels,
                axis=0
            )

            jumlah_pixel_objek = len(object_pixels)

            object_percentage = (
                jumlah_pixel_objek / object_mask.size
            ) * 100

    except Exception as e:

        st.error(
            f"Gagal membaca atau memproses gambar: {e}"
        )


# =========================================================
# 8. HALAMAN BERANDA
# =========================================================

if pilihan_menu == "Beranda":

    st.markdown(
        '<div class="section-title">Selamat Datang</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Aplikasi ini digunakan untuk melakukan "
        "pengolahan dan analisis citra digital "
        "menggunakan metode segmentasi Otsu "
        "dan ekstraksi fitur warna RGB."
    )

    st.write("### Fitur Utama")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="info-box">
            <h3>Input Citra</h3>
            <p>
                Memasukkan gambar dari perangkat
                untuk dianalisis.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Input Citra",
            key="btn_input",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Input Citra",)
        )

    with col2:

        st.markdown("""
        <div class="info-box">
            <h3>Preprocessing</h3>
            <p>
                Mengubah citra menjadi grayscale
                dan Gaussian Blur.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Preprocessing",
            key="btn_preprocessing",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Preprocessing",)
        )

    with col3:

        st.markdown("""
        <div class="info-box">
            <h3>Histogram</h3>
            <p>
                Menampilkan distribusi intensitas
                piksel citra.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Histogram",
            key="btn_histogram",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Histogram",)
        )

    col4, col5, col6 = st.columns(3)

    with col4:

        st.markdown("""
        <div class="info-box">
            <h3>Segmentasi Otsu</h3>
            <p>
                Memisahkan kelompok piksel
                berdasarkan intensitas.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Segmentasi Otsu",
            key="btn_otsu",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Segmentasi Otsu",)
        )

    with col5:

        st.markdown("""
        <div class="info-box">
            <h3>Ekstraksi RGB</h3>
            <p>
                Menghitung karakteristik warna
                merah, hijau, dan biru.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Ekstraksi RGB",
            key="btn_rgb",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Ekstraksi RGB",)
        )

    with col6:

        st.markdown("""
        <div class="info-box">
            <h3>Hasil Analisis</h3>
            <p>
                Menampilkan ringkasan hasil
                pengolahan citra.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Hasil Analisis",
            key="btn_hasil",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Hasil Analisis",)
        )

    st.divider()

    if uploaded_file is not None and image_rgb is not None:

        st.success("Gambar berhasil dimasukkan.")

        st.image(
            image_rgb,
            caption="Gambar yang akan dianalisis",
            use_container_width=True
        )

    else:

        st.info(
            "Silakan upload gambar melalui bagian "
            "Pengaturan Citra di sebelah kiri."
        )


# =========================================================
# 9. HALAMAN INPUT CITRA
# =========================================================

elif pilihan_menu == "Input Citra":

    st.markdown(
        '<div class="section-title">Input Citra</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Masukkan gambar yang ingin diproses. "
        "Aplikasi mendukung format JPG, JPEG, dan PNG."
    )

    if image_rgb is not None:

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                image_rgb,
                caption="Gambar Asli",
                use_container_width=True
            )

        with col2:

            st.markdown("#### Informasi Gambar")

            st.write(f"Nama file: {uploaded_file.name}")
            st.write(f"Lebar: {image_rgb.shape[1]} piksel")
            st.write(f"Tinggi: {image_rgb.shape[0]} piksel")
            st.write(f"Jumlah kanal warna: {image_rgb.shape[2]}")

            st.success("Gambar berhasil dibaca.")

    else:

        st.warning(
            "Belum ada gambar. Upload gambar melalui sidebar."
        )


# =========================================================
# 10. HALAMAN PREPROCESSING
# =========================================================

elif pilihan_menu == "Preprocessing":

    st.markdown(
        '<div class="section-title">Preprocessing Citra</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Tahap preprocessing digunakan untuk "
        "mempersiapkan citra sebelum dilakukan segmentasi."
    )

    if image_rgb is not None:

        col1, col2, col3 = st.columns(3)

        with col1:

            st.image(
                image_rgb,
                caption="Citra Asli",
                use_container_width=True
            )

        with col2:

            st.image(
                gray,
                caption="Citra Grayscale",
                use_container_width=True
            )

        with col3:

            st.image(
                blur,
                caption="Gaussian Blur",
                use_container_width=True
            )

        st.divider()

        st.markdown("#### Penjelasan Tahapan")

        st.write(
            "**1. Citra Asli:** gambar yang dimasukkan ke aplikasi."
        )

        st.write(
            "**2. Grayscale:** mengubah citra RGB menjadi "
            "citra keabuan."
        )

        st.write(
            "**3. Gaussian Blur:** mengurangi gangguan atau "
            "noise sebelum proses segmentasi."
        )

    else:

        st.warning("Upload gambar terlebih dahulu.")


# =========================================================
# 11. HALAMAN HISTOGRAM
# =========================================================

elif pilihan_menu == "Histogram":

    st.markdown(
        '<div class="section-title">Histogram Citra</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Histogram menunjukkan distribusi frekuensi "
        "intensitas piksel pada citra grayscale."
    )

    if image_rgb is not None and gray is not None:

        # MENGHITUNG FREKUENSI INTENSITAS

        histogram = np.bincount(
            gray.ravel(),
            minlength=256
        )

        intensitas = np.arange(256)

        total_pixel = gray.size

        intensitas_min = int(np.min(gray))

        intensitas_max = int(np.max(gray))

        intensitas_rata = float(np.mean(gray))

        st.markdown("#### Distribusi Intensitas Piksel")

        # MEMBUAT GRAFIK LEBAR DAN TINGGI

        fig, ax = plt.subplots(
            figsize=(20, 11),
            dpi=180
        )

        fig.patch.set_facecolor("white")

        ax.set_facecolor("white")

        # DIAGRAM BATANG HISTOGRAM

        ax.bar(
            intensitas,
            histogram,
            width=0.95,
            color="#0878c9",
            edgecolor="#063b78",
            linewidth=0.25
        )

        # SKALA LOGARITMIK
        # MEMPERJELAS BATANG DENGAN FREKUENSI KECIL

        ax.set_yscale("log")

        # GARIS RATA-RATA INTENSITAS

        ax.axvline(
            intensitas_rata,
            color="red",
            linewidth=3,
            linestyle="--",
            label=f"Rata-rata: {intensitas_rata:.2f}"
        )

        # JUDUL GRAFIK

        ax.set_title(
            "Histogram Intensitas Grayscale",
            fontsize=25,
            fontweight="bold",
            pad=25,
            color="#123e68"
        )

        # LABEL SUMBU X

        ax.set_xlabel(
            "Intensitas Piksel (0–255)",
            fontsize=19,
            fontweight="bold",
            labelpad=15
        )

        # LABEL SUMBU Y

        ax.set_ylabel(
            "Jumlah Piksel (Skala Logaritmik)",
            fontsize=19,
            fontweight="bold",
            labelpad=15
        )

        ax.set_xlim(-1, 256)

        # TAMPILAN ANGKA SUMBU X

        ax.set_xticks(
            np.arange(0, 256, 16)
        )

        ax.tick_params(
            axis="both",
            labelsize=15,
            length=8,
            width=1.5
        )

        # FORMAT JUMLAH PIXEL

        ax.yaxis.set_major_formatter(
            FuncFormatter(
                lambda x, pos: f"{x:,.0f}"
            )
        )

        # GRID GRAFIK

        ax.grid(
            axis="y",
            alpha=0.35,
            linestyle="--",
            linewidth=1
        )

        ax.set_axisbelow(True)

        # LEGENDA

        ax.legend(
            fontsize=16,
            loc="upper left"
        )

        # MENGATUR JARAK GRAFIK

        fig.tight_layout()

        # MENAMPILKAN GRAFIK MEMENUHI HALAMAN

        st.pyplot(
            fig,
            use_container_width=True,
            clear_figure=True
        )

        plt.close(fig)

        st.caption(
            "Catatan: Sumbu vertikal menggunakan skala logaritmik "
            "agar distribusi piksel dengan frekuensi berbeda "
            "tetap dapat terlihat. Angka pada sumbu vertikal "
            "tetap menunjukkan jumlah piksel sebenarnya."
        )

        st.divider()

        # INFORMASI HISTOGRAM

        st.markdown("#### Informasi Histogram")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Jumlah Piksel",
                f"{total_pixel:,}"
            )

        with col2:

            st.metric(
                "Intensitas Terendah",
                intensitas_min
            )

        with col3:

            st.metric(
                "Intensitas Tertinggi",
                intensitas_max
            )

        st.metric(
            "Rata-rata Intensitas Grayscale",
            f"{intensitas_rata:.2f}"
        )

    else:

        st.warning("Upload gambar terlebih dahulu.")


# =========================================================
# 12. HALAMAN SEGMENTASI OTSU
# =========================================================

elif pilihan_menu == "Segmentasi Otsu":

    st.markdown(
        '<div class="section-title">Segmentasi Otsu</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Metode Otsu digunakan untuk menentukan nilai "
        "ambang batas (threshold) secara otomatis "
        "berdasarkan histogram citra grayscale."
    )

    if image_rgb is not None:

        st.metric(
            "Nilai Threshold Otsu",
            f"{threshold:.0f}"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                object_mask,
                caption="Mask Segmentasi",
                use_container_width=True
            )

        with col2:

            st.image(
                segmented,
                caption="Hasil Segmentasi",
                use_container_width=True
            )

        st.divider()

        st.markdown("#### Informasi Segmentasi")

        st.write(f"Nilai threshold: {threshold:.0f}")

        st.write(
            f"Area piksel terpilih: {jumlah_pixel_objek:,}"
        )

        st.write(
            f"Persentase area terpilih: {object_percentage:.2f}%"
        )

    else:

        st.warning("Upload gambar terlebih dahulu.")


# =========================================================
# 13. HALAMAN EKSTRAKSI RGB
# =========================================================

elif pilihan_menu == "Ekstraksi RGB":

    st.markdown(
        '<div class="section-title">Ekstraksi Fitur Warna RGB</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Ekstraksi RGB digunakan untuk menghitung "
        "nilai rata-rata warna merah, hijau, dan biru "
        "pada piksel yang terpilih oleh mask segmentasi."
    )

    if image_rgb is not None:

        if mean_rgb is not None:

            red = float(mean_rgb[0])

            green = float(mean_rgb[1])

            blue = float(mean_rgb[2])

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Red (R)",
                    f"{red:.2f}"
                )

            with col2:

                st.metric(
                    "Green (G)",
                    f"{green:.2f}"
                )

            with col3:

                st.metric(
                    "Blue (B)",
                    f"{blue:.2f}"
                )

            st.divider()

            st.markdown("#### Tabel Hasil Ekstraksi")

            h1, h2 = st.columns(2)

            with h1:
                st.markdown("**Fitur Warna**")

            with h2:
                st.markdown("**Nilai Rata-rata**")

            st.divider()

            for nama, nilai in [
                ("Red (R)", red),
                ("Green (G)", green),
                ("Blue (B)", blue)
            ]:

                c1, c2 = st.columns(2)

                with c1:
                    st.write(nama)

                with c2:
                    st.write(f"{nilai:.2f}")

            st.divider()

            st.write(
                f"Jumlah piksel yang dianalisis: "
                f"{jumlah_pixel_objek:,}"
            )

        else:

            st.warning(
                "Tidak ada piksel yang terpilih. "
                "Ubah pengaturan area objek pada sidebar."
            )

    else:

        st.warning("Upload gambar terlebih dahulu.")


# =========================================================
# 14. HALAMAN HASIL ANALISIS
# =========================================================

elif pilihan_menu == "Hasil Analisis":

    st.markdown(
        '<div class="section-title">Hasil Analisis Citra</div>',
        unsafe_allow_html=True
    )

    if image_rgb is not None:

        st.markdown("#### Ringkasan Pengolahan Citra")

        if mean_rgb is not None:

            red = float(mean_rgb[0])

            green = float(mean_rgb[1])

            blue = float(mean_rgb[2])

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Threshold Otsu",
                    f"{threshold:.0f}"
                )

            with col2:

                st.metric(
                    "Jumlah Piksel Terpilih",
                    f"{jumlah_pixel_objek:,}"
                )

            with col3:

                st.metric(
                    "Area Terpilih",
                    f"{object_percentage:.2f}%"
                )

            st.divider()

            st.markdown("#### Hasil Fitur Warna")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Red (R)",
                    f"{red:.2f}"
                )

            with col2:

                st.metric(
                    "Green (G)",
                    f"{green:.2f}"
                )

            with col3:

                st.metric(
                    "Blue (B)",
                    f"{blue:.2f}"
                )

            st.divider()

            st.markdown("#### Visualisasi Hasil")

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    image_rgb,
                    caption="Citra Asli",
                    use_container_width=True
                )

            with col2:

                st.image(
                    segmented,
                    caption="Hasil Segmentasi",
                    use_container_width=True
                )

        else:

            st.warning(
                "Belum ada piksel objek yang dapat dianalisis. "
                "Silakan periksa pengaturan area objek."
            )

    else:

        st.warning("Upload gambar terlebih dahulu.")


# =========================================================
# 15. FOOTER
# =========================================================

st.divider()

st.markdown("""
<div class="footer">
    SISTEM PENGOLAHAN CITRA DIGITAL
    <br>
    Segmentasi Otsu dan Ekstraksi Fitur Warna RGB
</div>
""", unsafe_allow_html=True)

import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from PIL import Image
from io import BytesIO


# =========================================================
# 1. KONFIGURASI APLIKASI
# =========================================================

st.set_page_config(
    page_title="Sistem Pengolahan Citra Digital",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. FUNGSI NAVIGASI
# =========================================================

def pindah_menu(nama_menu):
    st.session_state["menu_utama"] = nama_menu


# =========================================================
# 3. DESAIN TAMPILAN
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f8fc;
}

.block-container {
    max-width: 100%;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

/* HEADER */

.header-container {
    background: linear-gradient(
        120deg,
        #063b78 0%,
        #0878c9 55%,
        #38a6e8 100%
    );
    padding: 30px 35px;
    border-radius: 14px;
    color: white;
    margin-bottom: 22px;
    box-shadow: 0 4px 12px rgba(0, 60, 120, 0.15);
}

.header-container h1 {
    color: white;
    font-size: 29px;
    font-weight: 700;
    margin: 0;
}

.header-container p {
    color: #e5f3ff;
    font-size: 14px;
    margin-top: 8px;
    margin-bottom: 0;
}

/* MENU NAVIGASI */

div[role="radiogroup"] {
    gap: 8px;
    flex-wrap: wrap;
}

div[role="radiogroup"] label {
    background-color: white;
    border: 1px solid #d8e3ef;
    border-radius: 8px;
    padding: 10px 16px;
    margin: 0;
    transition: all 0.2s ease;
}

div[role="radiogroup"] label:hover {
    border-color: #0878c9;
    background-color: #eaf5ff;
}

div[role="radiogroup"] label > div:first-child {
    display: none;
}

div[role="radiogroup"] label p {
    font-size: 13px;
    font-weight: 600;
    color: #23415e;
    margin: 0;
}

div[role="radiogroup"] label:has(input:checked) {
    background: #0878c9;
    border-color: #0878c9;
}

div[role="radiogroup"] label:has(input:checked) p {
    color: white;
}

/* KARTU FITUR */

.info-box {
    background: white;
    border: 1px solid #e1eaf3;
    padding: 18px;
    border-radius: 10px;
    margin-bottom: 15px;
    min-height: 145px;
}

.info-box h3 {
    color: #123e68;
    font-size: 17px;
    margin-bottom: 8px;
}

.info-box p {
    color: #64748b;
    font-size: 13px;
    margin-bottom: 10px;
}

/* TOMBOL */

div.stButton > button {
    background-color: #0878c9;
    color: white;
    border: 1px solid #0878c9;
    border-radius: 7px;
    font-weight: 600;
    font-size: 13px;
    transition: all 0.2s ease;
}

div.stButton > button:hover {
    background-color: #063b78;
    color: white;
    border-color: #063b78;
}

/* JUDUL BAGIAN */

.section-title {
    color: #123e68;
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 15px;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #8292a5;
    font-size: 12px;
    padding: 18px 0 5px 0;
}

/* AREA GRAFIK */

div[data-testid="stImage"] img {
    max-width: 100%;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. HEADER APLIKASI
# =========================================================

st.markdown("""
<div class="header-container">
    <h1>SISTEM PENGOLAHAN CITRA DIGITAL</h1>
    <p>
        Analisis citra menggunakan segmentasi Otsu
        dan ekstraksi fitur warna RGB
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 5. MENU UTAMA
# =========================================================

menu = [
    "Beranda",
    "Input Citra",
    "Preprocessing",
    "Histogram",
    "Segmentasi Otsu",
    "Ekstraksi RGB",
    "Hasil Analisis"
]

if "menu_utama" not in st.session_state:
    st.session_state["menu_utama"] = "Beranda"

pilihan_menu = st.radio(
    "Menu Utama",
    menu,
    horizontal=True,
    label_visibility="collapsed",
    key="menu_utama"
)

st.write("")


# =========================================================
# 6. SIDEBAR INPUT GAMBAR
# =========================================================

with st.sidebar:

    st.markdown("## Pengaturan Citra")
    st.caption("Masukkan gambar yang ingin dianalisis.")

    uploaded_file = st.file_uploader(
        "Upload gambar",
        type=["jpg", "jpeg", "png"],
        key="upload_gambar"
    )

    st.divider()

    st.markdown("### Pengaturan Segmentasi")

    polarity = st.radio(
        "Area objek pada mask:",
        ["Area terang", "Area gelap"],
        help=(
            "Pilih berdasarkan tampilan mask. "
            "Area putih akan dihitung sebagai objek."
        )
    )

    st.caption(
        "Area putih pada mask merupakan "
        "area yang akan dianalisis."
    )


# =========================================================
# 7. MEMPROSES GAMBAR
# =========================================================

image_rgb = None
gray = None
blur = None
threshold = None
mask = None
object_mask = None
segmented = None
object_pixels = None
mean_rgb = None
object_percentage = 0
jumlah_pixel_objek = 0

if uploaded_file is not None:

    try:

        image = Image.open(
            BytesIO(uploaded_file.getvalue())
        ).convert("RGB")

        image_rgb = np.array(image)

        image_bgr = cv2.cvtColor(
            image_rgb,
            cv2.COLOR_RGB2BGR
        )

        # GRAYSCALE

        gray = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2GRAY
        )

        # GAUSSIAN BLUR

        blur = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        # OTSU THRESHOLDING

        threshold, mask = cv2.threshold(
            blur,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # MENENTUKAN AREA OBJEK

        if polarity == "Area gelap":

            object_mask = cv2.bitwise_not(mask)

        else:

            object_mask = mask

        # HASIL SEGMENTASI

        segmented = cv2.bitwise_and(
            image_rgb,
            image_rgb,
            mask=object_mask
        )

        # EKSTRAKSI PIXEL OBJEK

        object_pixels = image_rgb[object_mask > 0]

        if object_pixels.size > 0:

            mean_rgb = np.mean(
                object_pixels,
                axis=0
            )

            jumlah_pixel_objek = len(object_pixels)

            object_percentage = (
                jumlah_pixel_objek / object_mask.size
            ) * 100

    except Exception as e:

        st.error(
            f"Gagal membaca atau memproses gambar: {e}"
        )


# =========================================================
# 8. HALAMAN BERANDA
# =========================================================

if pilihan_menu == "Beranda":

    st.markdown(
        '<div class="section-title">Selamat Datang</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Aplikasi ini digunakan untuk melakukan "
        "pengolahan dan analisis citra digital "
        "menggunakan metode segmentasi Otsu "
        "dan ekstraksi fitur warna RGB."
    )

    st.write("### Fitur Utama")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="info-box">
            <h3>Input Citra</h3>
            <p>
                Memasukkan gambar dari perangkat
                untuk dianalisis.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Input Citra",
            key="btn_input",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Input Citra",)
        )

    with col2:

        st.markdown("""
        <div class="info-box">
            <h3>Preprocessing</h3>
            <p>
                Mengubah citra menjadi grayscale
                dan Gaussian Blur.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Preprocessing",
            key="btn_preprocessing",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Preprocessing",)
        )

    with col3:

        st.markdown("""
        <div class="info-box">
            <h3>Histogram</h3>
            <p>
                Menampilkan distribusi intensitas
                piksel citra.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Histogram",
            key="btn_histogram",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Histogram",)
        )

    col4, col5, col6 = st.columns(3)

    with col4:

        st.markdown("""
        <div class="info-box">
            <h3>Segmentasi Otsu</h3>
            <p>
                Memisahkan kelompok piksel
                berdasarkan intensitas.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Segmentasi Otsu",
            key="btn_otsu",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Segmentasi Otsu",)
        )

    with col5:

        st.markdown("""
        <div class="info-box">
            <h3>Ekstraksi RGB</h3>
            <p>
                Menghitung karakteristik warna
                merah, hijau, dan biru.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Ekstraksi RGB",
            key="btn_rgb",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Ekstraksi RGB",)
        )

    with col6:

        st.markdown("""
        <div class="info-box">
            <h3>Hasil Analisis</h3>
            <p>
                Menampilkan ringkasan hasil
                pengolahan citra.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Buka Hasil Analisis",
            key="btn_hasil",
            use_container_width=True,
            on_click=pindah_menu,
            args=("Hasil Analisis",)
        )

    st.divider()

    if uploaded_file is not None and image_rgb is not None:

        st.success("Gambar berhasil dimasukkan.")

        st.image(
            image_rgb,
            caption="Gambar yang akan dianalisis",
            use_container_width=True
        )

    else:

        st.info(
            "Silakan upload gambar melalui bagian "
            "Pengaturan Citra di sebelah kiri."
        )


# =========================================================
# 9. HALAMAN INPUT CITRA
# =========================================================

elif pilihan_menu == "Input Citra":

    st.markdown(
        '<div class="section-title">Input Citra</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Masukkan gambar yang ingin diproses. "
        "Aplikasi mendukung format JPG, JPEG, dan PNG."
    )

    if image_rgb is not None:

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                image_rgb,
                caption="Gambar Asli",
                use_container_width=True
            )

        with col2:

            st.markdown("#### Informasi Gambar")

            st.write(f"Nama file: {uploaded_file.name}")
            st.write(f"Lebar: {image_rgb.shape[1]} piksel")
            st.write(f"Tinggi: {image_rgb.shape[0]} piksel")
            st.write(f"Jumlah kanal warna: {image_rgb.shape[2]}")

            st.success("Gambar berhasil dibaca.")

    else:

        st.warning(
            "Belum ada gambar. Upload gambar melalui sidebar."
        )


# =========================================================
# 10. HALAMAN PREPROCESSING
# =========================================================

elif pilihan_menu == "Preprocessing":

    st.markdown(
        '<div class="section-title">Preprocessing Citra</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Tahap preprocessing digunakan untuk "
        "mempersiapkan citra sebelum dilakukan segmentasi."
    )

    if image_rgb is not None:

        col1, col2, col3 = st.columns(3)

        with col1:

            st.image(
                image_rgb,
                caption="Citra Asli",
                use_container_width=True
            )

        with col2:

            st.image(
                gray,
                caption="Citra Grayscale",
                use_container_width=True
            )

        with col3:

            st.image(
                blur,
                caption="Gaussian Blur",
                use_container_width=True
            )

        st.divider()

        st.markdown("#### Penjelasan Tahapan")

        st.write(
            "**1. Citra Asli:** gambar yang dimasukkan ke aplikasi."
        )

        st.write(
            "**2. Grayscale:** mengubah citra RGB menjadi "
            "citra keabuan."
        )

        st.write(
            "**3. Gaussian Blur:** mengurangi gangguan atau "
            "noise sebelum proses segmentasi."
        )

    else:

        st.warning("Upload gambar terlebih dahulu.")


# =========================================================
# 11. HALAMAN HISTOGRAM
# =========================================================

elif pilihan_menu == "Histogram":

    st.markdown(
        '<div class="section-title">Histogram Citra</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Histogram menunjukkan distribusi frekuensi "
        "intensitas piksel pada citra grayscale."
    )

    if image_rgb is not None and gray is not None:

        # MENGHITUNG FREKUENSI INTENSITAS

        histogram = np.bincount(
            gray.ravel(),
            minlength=256
        )

        intensitas = np.arange(256)

        total_pixel = gray.size

        intensitas_min = int(np.min(gray))

        intensitas_max = int(np.max(gray))

        intensitas_rata = float(np.mean(gray))

        st.markdown("#### Distribusi Intensitas Piksel")

        # MEMBUAT GRAFIK LEBAR DAN TINGGI

        fig, ax = plt.subplots(
            figsize=(20, 11),
            dpi=180
        )

        fig.patch.set_facecolor("white")

        ax.set_facecolor("white")

        # DIAGRAM BATANG HISTOGRAM

        ax.bar(
            intensitas,
            histogram,
            width=0.95,
            color="#0878c9",
            edgecolor="#063b78",
            linewidth=0.25
        )

        # SKALA LOGARITMIK
        # MEMPERJELAS BATANG DENGAN FREKUENSI KECIL

        ax.set_yscale("log")

        # GARIS RATA-RATA INTENSITAS

        ax.axvline(
            intensitas_rata,
            color="red",
            linewidth=3,
            linestyle="--",
            label=f"Rata-rata: {intensitas_rata:.2f}"
        )

        # JUDUL GRAFIK

        ax.set_title(
            "Histogram Intensitas Grayscale",
            fontsize=25,
            fontweight="bold",
            pad=25,
            color="#123e68"
        )

        # LABEL SUMBU X

        ax.set_xlabel(
            "Intensitas Piksel (0–255)",
            fontsize=19,
            fontweight="bold",
            labelpad=15
        )

        # LABEL SUMBU Y

        ax.set_ylabel(
            "Jumlah Piksel (Skala Logaritmik)",
            fontsize=19,
            fontweight="bold",
            labelpad=15
        )

        ax.set_xlim(-1, 256)

        # TAMPILAN ANGKA SUMBU X

        ax.set_xticks(
            np.arange(0, 256, 16)
        )

        ax.tick_params(
            axis="both",
            labelsize=15,
            length=8,
            width=1.5
        )

        # FORMAT JUMLAH PIXEL

        ax.yaxis.set_major_formatter(
            FuncFormatter(
                lambda x, pos: f"{x:,.0f}"
            )
        )

        # GRID GRAFIK

        ax.grid(
            axis="y",
            alpha=0.35,
            linestyle="--",
            linewidth=1
        )

        ax.set_axisbelow(True)

        # LEGENDA

        ax.legend(
            fontsize=16,
            loc="upper left"
        )

        # MENGATUR JARAK GRAFIK

        fig.tight_layout()

        # MENAMPILKAN GRAFIK MEMENUHI HALAMAN

        st.pyplot(
            fig,
            use_container_width=True,
            clear_figure=True
        )

        plt.close(fig)

        st.caption(
            "Catatan: Sumbu vertikal menggunakan skala logaritmik "
            "agar distribusi piksel dengan frekuensi berbeda "
            "tetap dapat terlihat. Angka pada sumbu vertikal "
            "tetap menunjukkan jumlah piksel sebenarnya."
        )

        st.divider()

        # INFORMASI HISTOGRAM

        st.markdown("#### Informasi Histogram")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Jumlah Piksel",
                f"{total_pixel:,}"
            )

        with col2:

            st.metric(
                "Intensitas Terendah",
                intensitas_min
            )

        with col3:

            st.metric(
                "Intensitas Tertinggi",
                intensitas_max
            )

        st.metric(
            "Rata-rata Intensitas Grayscale",
            f"{intensitas_rata:.2f}"
        )

    else:

        st.warning("Upload gambar terlebih dahulu.")


# =========================================================
# 12. HALAMAN SEGMENTASI OTSU
# =========================================================

elif pilihan_menu == "Segmentasi Otsu":

    st.markdown(
        '<div class="section-title">Segmentasi Otsu</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Metode Otsu digunakan untuk menentukan nilai "
        "ambang batas (threshold) secara otomatis "
        "berdasarkan histogram citra grayscale."
    )

    if image_rgb is not None:

        st.metric(
            "Nilai Threshold Otsu",
            f"{threshold:.0f}"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                object_mask,
                caption="Mask Segmentasi",
                use_container_width=True
            )

        with col2:

            st.image(
                segmented,
                caption="Hasil Segmentasi",
                use_container_width=True
            )

        st.divider()

        st.markdown("#### Informasi Segmentasi")

        st.write(f"Nilai threshold: {threshold:.0f}")

        st.write(
            f"Area piksel terpilih: {jumlah_pixel_objek:,}"
        )

        st.write(
            f"Persentase area terpilih: {object_percentage:.2f}%"
        )

    else:

        st.warning("Upload gambar terlebih dahulu.")


# =========================================================
# 13. HALAMAN EKSTRAKSI RGB
# =========================================================

elif pilihan_menu == "Ekstraksi RGB":

    st.markdown(
        '<div class="section-title">Ekstraksi Fitur Warna RGB</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Ekstraksi RGB digunakan untuk menghitung "
        "nilai rata-rata warna merah, hijau, dan biru "
        "pada piksel yang terpilih oleh mask segmentasi."
    )

    if image_rgb is not None:

        if mean_rgb is not None:

            red = float(mean_rgb[0])

            green = float(mean_rgb[1])

            blue = float(mean_rgb[2])

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Red (R)",
                    f"{red:.2f}"
                )

            with col2:

                st.metric(
                    "Green (G)",
                    f"{green:.2f}"
                )

            with col3:

                st.metric(
                    "Blue (B)",
                    f"{blue:.2f}"
                )

            st.divider()

            st.markdown("#### Tabel Hasil Ekstraksi")

            h1, h2 = st.columns(2)

            with h1:
                st.markdown("**Fitur Warna**")

            with h2:
                st.markdown("**Nilai Rata-rata**")

            st.divider()

            for nama, nilai in [
                ("Red (R)", red),
                ("Green (G)", green),
                ("Blue (B)", blue)
            ]:

                c1, c2 = st.columns(2)

                with c1:
                    st.write(nama)

                with c2:
                    st.write(f"{nilai:.2f}")

            st.divider()

            st.write(
                f"Jumlah piksel yang dianalisis: "
                f"{jumlah_pixel_objek:,}"
            )

        else:

            st.warning(
                "Tidak ada piksel yang terpilih. "
                "Ubah pengaturan area objek pada sidebar."
            )

    else:

        st.warning("Upload gambar terlebih dahulu.")


# =========================================================
# 14. HALAMAN HASIL ANALISIS
# =========================================================

elif pilihan_menu == "Hasil Analisis":

    st.markdown(
        '<div class="section-title">Hasil Analisis Citra</div>',
        unsafe_allow_html=True
    )

    if image_rgb is not None:

        st.markdown("#### Ringkasan Pengolahan Citra")

        if mean_rgb is not None:

            red = float(mean_rgb[0])

            green = float(mean_rgb[1])

            blue = float(mean_rgb[2])

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Threshold Otsu",
                    f"{threshold:.0f}"
                )

            with col2:

                st.metric(
                    "Jumlah Piksel Terpilih",
                    f"{jumlah_pixel_objek:,}"
                )

            with col3:

                st.metric(
                    "Area Terpilih",
                    f"{object_percentage:.2f}%"
                )

            st.divider()

            st.markdown("#### Hasil Fitur Warna")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Red (R)",
                    f"{red:.2f}"
                )

            with col2:

                st.metric(
                    "Green (G)",
                    f"{green:.2f}"
                )

            with col3:

                st.metric(
                    "Blue (B)",
                    f"{blue:.2f}"
                )

            st.divider()

            st.markdown("#### Visualisasi Hasil")

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    image_rgb,
                    caption="Citra Asli",
                    use_container_width=True
                )

            with col2:

                st.image(
                    segmented,
                    caption="Hasil Segmentasi",
                    use_container_width=True
                )

        else:

            st.warning(
                "Belum ada piksel objek yang dapat dianalisis. "
                "Silakan periksa pengaturan area objek."
            )

    else:

        st.warning("Upload gambar terlebih dahulu.")


# =========================================================
# 15. FOOTER
# =========================================================

st.divider()

st.markdown("""
<div class="footer">
    SISTEM PENGOLAHAN CITRA DIGITAL
    <br>
    Segmentasi Otsu dan Ekstraksi Fitur Warna RGB
</div>
""", unsafe_allow_html=True)
