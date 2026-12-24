import streamlit.components.v1 as components
import plotly.express as px
import streamlit as st
import requests
import sys
import pandas as pd
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.database import detection_history


# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="CherryLeaf - Plant Health Monitoring",
    page_icon="🌿",
    layout="wide"
)


# ==========================================
# DESAIN WEBSITE
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #FFFFFF;
    color: #294B35;
}

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stToolbar"],
[data-testid="stDeployButton"] {
    display: none !important;
}

[data-testid="stHeader"] {
    background: #FFFFFF;
}

#MainMenu, footer {
    visibility: hidden;
}

.brand-title {
    color: #527C5A;
    font-size: 30px;
    font-weight: 750;
}

.brand-caption {
    color: #849584;
    font-size: 13px;
}

h1, h2, h3 {
    color: #294B35 !important;
}

[data-testid="stMetric"] {
    background-color: #F5F8F2;
    border: 1px solid #E5EDE2;
    border-radius: 14px;
    padding: 20px;
}

[data-testid="stMetricValue"] {
    color: #527C5A;
}

.stButton > button {
    background-color: #527C5A;
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 0.55rem 1.2rem;
}

.stButton > button:hover {
    background-color: #294B35;
    color: white;
}

hr {
    border-color: #E5EDE2;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER DAN NAVIGASI
# ==========================================

col_logo, col_menu = st.columns(
    [2, 3],
    vertical_alignment="center"
)

with col_logo:
    st.markdown("""
        <div class="brand-title">🌿 CherryLeaf</div>
        <div class="brand-caption">
            AI Plant Health Monitoring
        </div>
    """, unsafe_allow_html=True)

with col_menu:
    page = st.radio(
        "Navigasi",
        ["Home", "Dashboard", "Deteksi", "Riwayat"],
        horizontal=True,
        label_visibility="collapsed",
        key="main_navigation"
    )

st.divider()


# ==========================================
# FUNGSI MENGAMBIL STATISTIK
# ==========================================

def get_statistics():

    pipeline = [
        {
            "$match": {
                "is_test": {"$ne": True}
            }
        },
        {
            "$group": {
                "_id": None,
                "total": {"$sum": 1},
                "healthy": {
                    "$sum": {
                        "$cond": [
                            {"$eq": ["$prediction", "healthy"]},
                            1,
                            0
                        ]
                    }
                },
                "powdery_mildew": {
                    "$sum": {
                        "$cond": [
                            {
                                "$in": [
                                    "$prediction",
                                    [
                                        "Powdery_Mildew",
                                        "Powdery_mildew",
                                        "powdery_mildew"
                                    ]
                                ]
                            },
                            1,
                            0
                        ]
                    }
                }
            }
        }
    ]

    result = list(detection_history.aggregate(pipeline))

    if result:
        return (
            result[0]["total"],
            result[0]["healthy"],
            result[0]["powdery_mildew"]
        )

    return 0, 0, 0


# ==========================================
# FUNGSI MENAMPILKAN RIWAYAT
# ==========================================


def show_history():

    history_data = list(
        detection_history.find(
            {"is_test": {"$ne": True}},
            {
                "_id": 0,
                "filename": 1,
                "prediction": 1,
                "confidence": 1,
                "location": 1,
                "created_at": 1
            }
        ).sort("created_at", -1)
    )

    if history_data:

        history_df = pd.DataFrame(history_data)
        history_df = pd.DataFrame(history_data)

        total = len(history_df)

        # FORMAT DATA
        history_df["confidence"] = pd.to_numeric(
            history_df["confidence"],
            errors="coerce"
        ).fillna(0).clip(0, 100)

        history_df["created_at"] = pd.to_datetime(
            history_df["created_at"],
            errors="coerce"
        )

        # NORMALISASI NAMA PREDIKSI
        history_df["prediction"] = (
    history_df["prediction"]
    .astype(str)
    .str.strip()
    .str.lower()
    .replace({
        "healthy": "Healthy",
        "powdery_mildew": "Powdery Mildew",
        "powdery_mildew ": "Powdery Mildew",
        "powdery_mildew": "Powdery Mildew",
        "powdery_mildew": "Powdery Mildew"
    })
)

        history_df["prediction"] = history_df["prediction"].replace({
            "healthy": "Healthy",
            "powdery_mildew": "Powdery Mildew",
            "powdery_mildew ": "Powdery Mildew"
        })

        # FILTER DAN PENCARIAN
        st.subheader("Detection Records")

        filter_col, search_col = st.columns([1, 2])

        with filter_col:
            selected_filter = st.selectbox(
            "Filter Hasil",
            [
                "Semua Hasil",
                "Healthy",
                "Powdery Mildew"
            ],
            key="history_filter"
        )

        with search_col:
            search_text = st.text_input(
                "Cari Data",
                placeholder="Cari nama file atau lokasi...",
                key="history_search"
            )

        filtered_df = history_df.copy()

        if selected_filter == "Healthy":
            filtered_df = filtered_df[
                filtered_df["prediction"] == "Healthy"
            ]

        elif selected_filter == "Powdery Mildew":
            filtered_df = filtered_df[
                filtered_df["prediction"] == "Powdery Mildew"
            ]

        if search_text:
            mask = (
                filtered_df["filename"].astype(str).str.contains(
                    search_text, case=False, na=False
                )
                |
                filtered_df["location"].astype(str).str.contains(
                    search_text, case=False, na=False
                )
            )

            filtered_df = filtered_df[mask]

        st.caption(
            f"Menampilkan {len(filtered_df)} dari {total} data deteksi."
        )

      
        # ==========================================
        # FORMAT TABEL RIWAYAT
        # ==========================================

        display_df = filtered_df.rename(columns={
            "filename": "Nama File",
            "prediction": "Hasil Prediksi",
            "confidence": "Confidence",
            "location": "Lokasi",
            "created_at": "Waktu Deteksi"
        })

        display_df = display_df[
            [
                "Nama File",
                "Hasil Prediksi",
                "Confidence",
                "Lokasi",
                "Waktu Deteksi"
            ]
        ].copy()

        # TAMBAHKAN NOMOR URUT
        display_df.insert(
            0,
            "No.",
            range(1, len(display_df) + 1)
        )

        # FORMAT CONFIDENCE DAN TANGGAL
        display_df["Confidence"] = pd.to_numeric(
            display_df["Confidence"],
            errors="coerce"
        ).fillna(0).clip(0, 100)

        # STYLE TABEL
        styled_table = (
            display_df.style
            .format({
                "Confidence": "{:.1f}%",
                "Waktu Deteksi": lambda x: (
                    x.strftime("%d %b %Y, %H:%M")
                    if pd.notna(x) else "-"
                )
            })
            .bar(
                subset=["Confidence"],
                color="#ffff",
                vmin=0,
                vmax=100
            )
            .set_table_styles([
                {
                    "selector": "th.col_heading",
                    "props": [
                        ("text-align", "center"),
                        ("font-weight", "bold"),
                        ("color", "#294B35"),
                        ("background-color", "#F1F7EF"),
                        ("padding", "12px")
                    ]
                },
                {
                    "selector": "td",
                    "props": [
                        ("padding", "12px"),
                        ("vertical-align", "middle")
                    ]
                },
                {
                    "selector": "table",
                    "props": [
                        ("width", "100%"),
                        ("border-collapse", "collapse"),
                        ("border", "1px solid #E2EDE0")
                    ]
                }
            ])
            .hide(axis="index")
        )

        st.markdown(
            styled_table.to_html(),
            unsafe_allow_html=True
        )

    else:
        st.info("Belum ada riwayat deteksi.")



# ==========================================
# RESET FORM DETEKSI
# ==========================================

def reset_detection_form(key_prefix):
    version_key = f"{key_prefix}_form_version"

    st.session_state[version_key] = (
        st.session_state.get(version_key, 0) + 1
    )

    st.session_state[f"{key_prefix}_scroll_top"] = True


# ==========================================
# FUNGSI FORM DETEKSI
# ==========================================

def show_detection_form(key_prefix):

    version_key = f"{key_prefix}_form_version"

    if version_key not in st.session_state:
        st.session_state[version_key] = 0

    version = st.session_state[version_key]

        # ANCHOR BAGIAN UPLOAD
    st.markdown(
        f'<div id="{key_prefix}-upload-section"></div>',
        unsafe_allow_html=True
    )


 
    # SMOOTH SCROLL KE UPLOAD GAMBAR
    if st.session_state.get(f"{key_prefix}_scroll_top", False):

        st.session_state[f"{key_prefix}_scroll_top"] = False

        components.html(
            """
            <script>
            const parentDoc = window.parent.document;

            setTimeout(() => {

                const upload = parentDoc.querySelector(
                    '[data-testid="stFileUploader"]'
                );

                const scrollContainer = parentDoc.querySelector(
                    '[data-testid="stMain"]'
                );

                if (upload && scrollContainer) {

                    const start = scrollContainer.scrollTop;

                    const destination =
                        upload.getBoundingClientRect().top
                        - scrollContainer.getBoundingClientRect().top
                        + start - 110;

                    const duration = 1000;
                    const startTime = performance.now();

                    function animateScroll(currentTime) {

                        const elapsed = currentTime - startTime;
                        const progress = Math.min(elapsed / duration, 1);
                        const eased =
                            progress < 0.5
                                ? 4 * progress * progress * progress
                                : 1 - Math.pow(-2 * progress + 2, 3) / 2;

                        scrollContainer.scrollTop =
                            start + (destination - start) * eased;

                        if (progress < 1) {
                            requestAnimationFrame(animateScroll);
                        }
                    }

                    requestAnimationFrame(animateScroll);
                }

            }, 500);
            </script>
            """,
            height=0
        )

    uploaded_file = st.file_uploader(
        "Unggah gambar daun ceri",
        type=["jpg", "jpeg", "png"],
        key=f"{key_prefix}_upload_{version}"
    )

    location = st.text_input(
        "Lokasi Pengambilan Gambar",
        placeholder="Contoh: Denpasar, Bali",
        key=f"{key_prefix}_location_{version}"
    )

    if uploaded_file is not None:

        st.image(
            uploaded_file,
            caption="Gambar yang diunggah",
            use_container_width=True
        )

        if st.button(
            "Prediksi Sekarang",
            key=f"{key_prefix}_predict_{version}"
        ):

            if not location.strip():
                st.error("Lokasi wajib diisi.")

            else:

                with st.spinner("Sedang memproses gambar..."):

                    try:

                        response = requests.post(
                            "http://127.0.0.1:8000/predict",
                            files={
                                "file": (
                                    uploaded_file.name,
                                    uploaded_file.getvalue(),
                                    uploaded_file.type
                                )
                            },
                            data={
                                "location": location.strip()
                            },
                            timeout=120
                        )

                        if response.status_code == 200:

                            result = response.json()

                            st.success("Prediksi berhasil!")

                            st.write(
                                "**Hasil Prediksi:**",
                                result["prediction"]
                            )

                            st.write(
                                "**Confidence:**",
                                f'{result["confidence"]:.2f}%'
                            )

                            st.write(
                                "**Rekomendasi:**",
                                result["treatment"]
                            )

                            st.divider()

                            st.button(
                                "Deteksi Daun Lain",
                                key=f"{key_prefix}_reset_{version}",
                                on_click=reset_detection_form,
                                args=(key_prefix,)
                            )

                        else:

                            st.error(
                                response.json().get(
                                    "detail",
                                    "Prediksi gagal."
                                )
                            )

                    except requests.exceptions.RequestException as e:

                        st.error(f"Gagal menghubungi API: {e}")

# ==========================================
# HALAMAN HOME
# ==========================================

if page == "Home":

    st.title("Welcome to CherryLeaf 🌿")

    st.write(
        "Sistem deteksi penyakit daun ceri "
        "berbasis kecerdasan buatan."
    )

    st.markdown("""
        **Jaga kesehatan tanaman ceri dengan deteksi lebih awal.**

        Unggah gambar daun untuk mengetahui kondisi tanaman
        dan mendapatkan rekomendasi penanganan.
    """)

    st.divider()

    # ==========================================
    # INFORMASI PERBEDAAN DAUN
    # ==========================================

    st.subheader("Know Your Cherry Leaves 🌿")

    st.write(
        "Kenali perbedaan karakteristik daun ceri sehat "
        "dan daun yang terinfeksi Powdery Mildew."
    )

    healthy_col, disease_col = st.columns(2)

    with healthy_col:
        st.markdown("""
        <div style="
            background: #F1F7EF;
            padding: 25px;
            border-radius: 16px;
            border: 1px solid #DDEBDD;
            min-height: 280px;
        ">
            <h3 style="color: #416B45;">🌿 Healthy Leaves</h3>
            <p style="color: #718273; line-height: 1.8;">
                <b>Daun Sehat</b>
            </p>
            <ul style="color: #526B55; line-height: 2;">
                <li>Warna daun hijau alami.</li>
                <li>Permukaan daun relatif bersih.</li>
                <li>Tidak terlihat lapisan putih seperti tepung.</li>
                <li>Struktur daun terlihat normal.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with disease_col:
        st.markdown("""
        <div style="
            background: #F8F5EC;
            padding: 25px;
            border-radius: 16px;
            border: 1px solid #EEE6D4;
            min-height: 280px;
        ">
            <h3 style="color: #806A42;">🍂 Powdery Mildew</h3>
            <p style="color: #817765; line-height: 1.8;">
                <b>Daun Terinfeksi Jamur</b>
            </p>
            <ul style="color: #817765; line-height: 2;">
                <li>Muncul bercak putih menyerupai tepung.</li>
                <li>Lapisan putih dapat terlihat pada permukaan daun.</li>
                <li>Daun dapat mengalami perubahan bentuk.</li>
                <li>Infeksi dapat mengganggu pertumbuhan daun.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    st.markdown(
        "<div style='height: 12px;'></div>",
        unsafe_allow_html=True
    )
    st.caption(
    "Kenali karakteristik daun ceri untuk membantu "
    "identifikasi awal kondisi kesehatan tanaman."
)



# ==========================================
# HALAMAN DASHBOARD
# ==========================================

elif page == "Dashboard":

    st.title("Dashboard Monitoring")

    st.write(
        "Ringkasan hasil deteksi dan kondisi kesehatan daun ceri."
    )

    total, healthy, powdery_mildew = get_statistics()

    st.subheader("Ringkasan Deteksi")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Deteksi", total)

    with col2:
        st.metric("Daun Sehat", healthy)

    with col3:
        st.metric("Powdery Mildew", powdery_mildew)

    st.divider()

    st.subheader("Distribusi Kondisi Daun")

    chart_data = {
        "Kategori": ["Daun Sehat", "Powdery Mildew"],
        "Jumlah": [healthy, powdery_mildew]
    }

    fig = px.bar(
        chart_data,
        x="Kategori",
        y="Jumlah",
        color_discrete_sequence=["#83A985"],
        text="Jumlah"
    )

    max_value = max(chart_data["Jumlah"]) if chart_data["Jumlah"] else 0

    fig.update_yaxes(
        range=[0, max(1, max_value + 2)],
        tick0=0,
        title="Jumlah"
    )

    fig.update_xaxes(
        title="Kategori"
    )

    fig.update_traces(
        textposition="outside"
    )

    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font_color="#294B35",
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

   
    st.subheader("Distribusi Deteksi Berdasarkan Lokasi")

    try:
        response = requests.get(
            "http://127.0.0.1:8000/statistics/location",
            timeout=10
        )
        response.raise_for_status()

        location_result = response.json()

        if location_result:
            location_data = {
                "Lokasi": [
                    item["location"] for item in location_result
                ],
                "Jumlah Deteksi": [
                    item["total_detections"] for item in location_result
                ]
            }

            fig = px.bar(
                location_data,
                x="Lokasi",
                y="Jumlah Deteksi",
                color_discrete_sequence=["#A9BEA2"],
                text="Jumlah Deteksi"
            )

            max_value = max(location_data["Jumlah Deteksi"])

            fig.update_yaxes(
                range=[0, max_value + 2],
                tick0=0,
                title="Jumlah Deteksi"
            )

            fig.update_xaxes(
                title="Lokasi"
            )

            fig.update_traces(
                textposition="outside"
            )

            fig.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                font_color="#294B35",
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("Belum ada data deteksi berdasarkan lokasi.")

    except requests.exceptions.RequestException as e:
        st.error(f"Gagal mengambil data lokasi: {e}")

    # ==========================================
    # DISTRIBUSI DETEKSI BERDASARKAN WAKTU
    # ==========================================

    st.divider()

    st.subheader("Distribusi Deteksi Berdasarkan Waktu")

    try:
        time_data = list(
            detection_history.find(
                {
                    "is_test": {"$ne": True},
                    "created_at": {"$exists": True, "$ne": None}
                },
                {
                    "_id": 0,
                    "created_at": 1
                }
            )
        )

        if time_data:

            time_df = pd.DataFrame(time_data)

            time_df["created_at"] = pd.to_datetime(
                time_df["created_at"],
                errors="coerce"
            )

            time_df = time_df.dropna(subset=["created_at"])

            if not time_df.empty:

                time_df["Bulan"] = (
                    time_df["created_at"]
                    .dt.to_period("M")
                    .astype(str)
                )

                monthly_data = (
                    time_df.groupby("Bulan")
                    .size()
                    .reset_index(name="Jumlah Deteksi")
                    .sort_values("Bulan")
                )

                fig = px.bar(
                    monthly_data,
                    x="Bulan",
                    y="Jumlah Deteksi",
                    text="Jumlah Deteksi",
                    color_discrete_sequence=["#83A985"]
                )

                fig.update_traces(
                    textposition="outside"
                )

                fig.update_xaxes(
                    type="category"
                )

                fig.update_layout(
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    font_color="#294B35",
                    xaxis_title="Bulan",
                    yaxis_title="Jumlah Deteksi",
                    showlegend=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:
                st.info("Data waktu deteksi belum tersedia.")

        else:
            st.info("Belum ada data deteksi berdasarkan waktu.")

    except Exception as e:
        st.error(f"Gagal mengambil data waktu deteksi: {e}")

# ==========================================
# HALAMAN DETEKSI
# ==========================================

elif page == "Deteksi":

    st.title("Deteksi Penyakit Daun Ceri 🌱")

    st.write(
        "Unggah gambar daun ceri untuk mendapatkan "
        "hasil klasifikasi menggunakan model CNN."
    )

    st.divider()

    show_detection_form("detection")


# ==========================================
# HALAMAN RIWAYAT
# ==========================================

elif page == "Riwayat":

    st.title("Riwayat Deteksi")

    st.write(
        "Daftar seluruh hasil deteksi penyakit daun ceri."
    )

    st.divider()

    show_history()
