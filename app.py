from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Sales · Advertising ROI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.stApp {
    background: radial-gradient(circle at top left, #1e293b 0%, #0f172a 45%, #020617 100%);
    color: #f1f5f9;
}

[data-testid="stHeader"] {
    display: none;
}

.block-container {
    max-width: 1160px;
    padding-top: 0.75rem;
    padding-bottom: 2rem;
}

/* Header Card */
.hero-card {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.85) 0%, rgba(15, 23, 42, 0.9) 100%);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 16px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
}
.hero-badge {
    display: inline-block;
    background: rgba(59, 130, 246, 0.15);
    color: #60a5fa;
    border: 1px solid rgba(96, 165, 250, 0.3);
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    margin-bottom: 0.6rem;
    letter-spacing: 0.02em;
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0 0 0.35rem 0;
    line-height: 1.2;
}
.hero-subtitle {
    font-size: 0.95rem;
    color: #94a3b8;
    margin: 0;
}

/* Form & Containers */
[data-testid="stForm"] {
    background: rgba(30, 41, 59, 0.72);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 16px;
    padding: 1.25rem 1.35rem;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.2);
}

.section-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
    margin: 0.25rem 0 0.6rem 0;
}

/* Metric Cards */
[data-testid="stMetric"] {
    background: rgba(30, 41, 59, 0.75);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.18);
}
[data-testid="stMetricLabel"] {
    font-size: 0.82rem;
    font-weight: 500;
    color: #94a3b8;
}
[data-testid="stMetricValue"] {
    font-size: 1.55rem;
    font-weight: 700;
    color: #f8fafc;
}

/* Buttons */
.stButton button, [data-testid="stFormSubmitButton"] button {
    border-radius: 10px;
    font-weight: 600;
    padding: 0.55rem 1rem;
    transition: all 0.15s ease;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: rgba(15, 23, 42, 0.75);
    padding: 0.3rem;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.16);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    padding: 0.45rem 1rem;
    font-weight: 500;
    color: #94a3b8;
}
.stTabs [aria-selected="true"] {
    background: rgba(51, 65, 85, 0.9) !important;
    color: #f8fafc !important;
    font-weight: 600;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.2);
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def muat_model():
    return joblib.load(Path(__file__).parent / "semua_model.joblib")


paket = muat_model()
hasil = paket["hasil"]
st.session_state.setdefault("riwayat", [])

st.markdown(
    """
<div class="hero-card">
    <div class="hero-badge">Machine Learning · Regresi</div>
    <h1 class="hero-title">📈 Prediksi Sales</h1>
    <p class="hero-subtitle">Simulasikan alokasi budget iklan TV, Radio, dan Newspaper untuk memperkirakan penjualan menggunakan berbagai model regresi.</p>
</div>
""",
    unsafe_allow_html=True,
)

kiri, kanan = st.columns([1, 2], gap="large")

with kiri:
    st.markdown('<div class="section-label">1. Konfigurasi Model</div>', unsafe_allow_html=True)
    pilih_model = st.selectbox(
        "Model Regresi",
        list(hasil["Model"].unique()),
        help="Pilih algoritma regresi yang akan digunakan untuk memprediksi penjualan.",
    )
    pilih_split = st.selectbox(
        "Rasio Split (Train : Test)",
        list(hasil["Split"].unique()),
        help="Proporsi pembagian data latih dan data uji saat model dilatih.",
    )

    with st.form("form_prediksi"):
        st.markdown('<div class="section-label">2. Budget Iklan ($)</div>', unsafe_allow_html=True)
        tv = st.number_input(
            "TV Ad Budget ($)",
            min_value=0.0,
            value=150.0,
            step=10.0,
            format="%.1f",
            help="Anggaran iklan televisi (dalam ribuan dolar).",
        )
        radio = st.number_input(
            "Radio Ad Budget ($)",
            min_value=0.0,
            value=25.0,
            step=5.0,
            format="%.1f",
            help="Anggaran iklan radio (dalam ribuan dolar).",
        )
        koran = st.number_input(
            "Newspaper Ad Budget ($)",
            min_value=0.0,
            value=30.0,
            step=5.0,
            format="%.1f",
            help="Anggaran iklan surat kabar (dalam ribuan dolar).",
        )

        kirim = st.form_submit_button("Hitung Prediksi Sales", type="primary", use_container_width=True)

kunci = (pilih_split, pilih_model)

if kirim:
    input_baru = pd.DataFrame([[tv, radio, koran]], columns=paket["kolom"])
    sales = float(paket["model"][kunci].predict(input_baru)[0])
    total_budget = round(tv + radio + koran, 2)
    catatan = {
        "Split": pilih_split,
        "Model": pilih_model,
        "TV": tv,
        "Radio": radio,
        "Newspaper": koran,
        "Total Budget": total_budget,
        "Perkiraan Sales": round(sales, 2),
    }
    st.session_state.riwayat = [catatan, *st.session_state.riwayat][:10]

with kanan:
    tab_hasil, tab_evaluasi, tab_banding = st.tabs(
        ["📊 Hasil Prediksi", "🎯 Evaluasi Model", "⚖️ Perbandingan"]
    )

    with tab_hasil:
        if st.session_state.riwayat:
            riwayat = pd.DataFrame(st.session_state.riwayat)
            terbaru = riwayat.iloc[0]

            delta_sales = None
            if len(riwayat) > 1:
                selisih = terbaru["Perkiraan Sales"] - riwayat.iloc[1]["Perkiraan Sales"]
                delta_sales = f"{selisih:+.2f} vs sebelumnya"

            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Perkiraan Sales",
                f"{terbaru['Perkiraan Sales']:.2f}",
                delta=delta_sales,
            )
            m2.metric("Total Budget Iklan", f"${terbaru['Total Budget']:,.1f}")
            m3.metric("Model Aktif", f"{terbaru['Model']}", delta=f"Split {terbaru['Split']}", delta_color="off")

            st.markdown("##### Tren Riwayat Prediksi")
            grafik = riwayat.iloc[::-1].assign(
                Urutan=[f"#{i}" for i in range(1, len(riwayat) + 1)]
            )
            st.bar_chart(grafik, x="Urutan", y="Perkiraan Sales", color="#2563eb", use_container_width=True)

            st.markdown("##### Detail Riwayat (Maks. 10 Terakhir)")
            st.dataframe(
                riwayat,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "TV": st.column_config.NumberColumn("TV ($)", format="$%.1f"),
                    "Radio": st.column_config.NumberColumn("Radio ($)", format="$%.1f"),
                    "Newspaper": st.column_config.NumberColumn("Newspaper ($)", format="$%.1f"),
                    "Total Budget": st.column_config.NumberColumn("Total ($)", format="$%.1f"),
                    "Perkiraan Sales": st.column_config.NumberColumn("Perkiraan Sales", format="%.2f"),
                },
            )
            st.button("🗑️ Hapus Riwayat", on_click=st.session_state.riwayat.clear)
        else:
            st.info(
                "👈 **Mulai Simulasi:** Atur model, rasio split, dan budget iklan di panel sebelah kiri, lalu klik **Hitung Prediksi Sales**."
            )

    with tab_evaluasi:
        skor = hasil[(hasil["Split"] == pilih_split) & (hasil["Model"] == pilih_model)].iloc[0]
        st.caption(f"Menampilkan metrik evaluasi untuk **{pilih_model}** dengan split **{pilih_split}**.")
        a, b, c = st.columns(3)
        a.metric(
            "R² Test",
            f"{skor['R2 Test']:.4f}",
            help="Koefisien determinasi pada data uji (mendekati 1.0 berarti semakin akurat).",
        )
        b.metric(
            "MAE",
            f"{skor['MAE']:.4f}",
            help="Mean Absolute Error — rata-rata selisih absolut prediksi (semakin kecil semakin baik).",
        )
        c.metric(
            "RMSE",
            f"{skor['RMSE']:.4f}",
            help="Root Mean Squared Error — penalti lebih besar untuk error yang jauh (semakin kecil semakin baik).",
        )
        st.markdown("##### Sebaran Nilai Aktual vs Prediksi")
        st.scatter_chart(paket["prediksi"][kunci], x="Actual", y="Predicted", color="#2563eb")

    with tab_banding:
        hasil_urut = hasil.sort_values(by="R2 Test", ascending=False).reset_index(drop=True)
        terbaik = hasil_urut.iloc[0]
        st.success(
            f"🏆 **Model Terbaik (R² Test Tertinggi):** {terbaik['Model']} (Split {terbaik['Split']}) — R² = `{terbaik['R2 Test']:.4f}`, RMSE = `{terbaik['RMSE']:.4f}`"
        )
        st.dataframe(hasil_urut.round(4), hide_index=True, use_container_width=True)
