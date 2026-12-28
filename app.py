import io
import json
import datetime as dt
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin

# =====================================================================
# BAGIAN 1: PREPROCESSING
# Definisi di bawah HARUS identik dengan yang dipakai saat melatih model di notebook,
# karena model .joblib menyimpan referensi ke fungsi/kelas ini (clean_data, QuantileClipper).
# =====================================================================
PH = ["?", "-", "tidak diisi", "nan", ""]
TEXT_COLS = ["customer_city", "customer_segment", "order_priority", "delivery_status",
             "package_size", "product_category", "order_value_band", "payment_method",
             "shipping_method", "preferred_contact_channel", "product_certification"]
NUM_AS_TEXT = ["product_weight_kg", "promised_delivery_days", "customer_rating", "delivery_attempts"]


def clean_data(d, drop_extra=()):
    """Pembersihan berbasis aturan tetap (tidak belajar dari data), aman dijalankan sebelum split."""
    d = d.copy()
    for c in TEXT_COLS:
        s = d[c].astype("string").str.strip().str.lower()
        d[c] = s.where(~s.isin(PH))
    d["order_value_band"] = d["order_value_band"].replace({"oct-49": "10-49"})

    for c in NUM_AS_TEXT:
        d[c] = pd.to_numeric(d[c].astype("string").str.strip(), errors="coerce")

    d.loc[~d["customer_rating"].between(1, 5), "customer_rating"] = np.nan
    d.loc[d["warehouse_processing_hours"] < 0, "warehouse_processing_hours"] = np.nan

    age = d["account_age_months"].astype("string").str.strip().str.lower()
    age = age.str.replace(" months", "", regex=False).replace({">20": "21", "<1": "0.5"})
    d["account_age_months"] = pd.to_numeric(age, errors="coerce")

    tgl = pd.to_datetime(d["order_date"], errors="coerce")
    d["order_month"] = tgl.dt.month
    d["order_dow"] = tgl.dt.dayofweek
    d["has_certification"] = d["product_certification"].notna().astype(int)

    for c in TEXT_COLS:
        d[c] = d[c].astype(object).where(d[c].notna(), np.nan)
    for c in NUM_AS_TEXT + ["account_age_months", "order_month", "order_dow", "has_certification"]:
        d[c] = d[c].astype("float64")

    d = d.drop(columns=["order_id", "order_date", "order_date_dt", "origin_zone_code",
                        "product_certification", "return_reason"] + list(drop_extra),
               errors="ignore")
    return d


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Memotong outlier di persentil bawah/atas; batas dipelajari dari data latih saja."""
    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.lo_ = X.quantile(self.lower).values
        self.hi_ = X.quantile(self.upper).values
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

# Pastikan model yang disimpan dari notebook (referensi __main__) bisa menemukan kedua definisi ini
sys.modules["__main__"].clean_data = clean_data
sys.modules["__main__"].QuantileClipper = QuantileClipper

# =====================================================================
# BAGIAN 2: APLIKASI STREAMLIT
# =====================================================================
st.set_page_config(page_title="Prediksi Retur Pesanan", layout="wide",
                   initial_sidebar_state="collapsed")

ACCENT = "#0F766E"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp li,
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.result, .result div, .result span, .result p, .topbar, .topbar div, .sect { font-family: 'Inter', system-ui, 'Segoe UI', sans-serif; }
div[data-testid="stColumn"]:has(.result-anchor), div[data-testid="column"]:has(.result-anchor) {
    position: sticky; top: 1.2rem; align-self: flex-start; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
header[data-testid="stHeader"] { display: none !important; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1240px; }

.topbar { display:flex; align-items:baseline; justify-content:space-between;
          border-bottom: 1px solid #E5E7EB; padding-bottom: .9rem; margin-bottom: 1.1rem; }
.topbar .brand { font-size: .72rem; letter-spacing: .12em; text-transform: uppercase;
                 color: #6B7280; font-weight: 600; }
.topbar .title { font-size: 1.55rem; font-weight: 650; color: #111827; letter-spacing: -0.01em; margin: .15rem 0 0; }
.topbar .meta { font-size: .8rem; color: #6B7280; text-align: right; }

.sect { font-size: .72rem; letter-spacing: .09em; text-transform: uppercase; color: #6B7280;
        font-weight: 600; margin: 0 0 .5rem; }

.stApp [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 10px; border-color: #E5E7EB; background: #FFFFFF; }
[data-testid="stForm"] { border: none !important; padding: 0 !important; background: transparent !important; }
[data-testid="stForm"] [data-testid="stVerticalBlockBorderWrapper"] { margin-bottom: .2rem; }

.stApp [data-testid="stFormSubmitButton"] button[kind="primary"],
.stApp button[kind="primary"] { background: #0F766E; border-color: #0F766E; color: #fff; font-weight: 600; border-radius: 8px; }
.stApp button[kind="primary"]:hover { background: #115E59; border-color: #115E59; }
.stApp button[kind="secondary"] { border-radius: 8px; font-size: .82rem; }

.result { background:#FFFFFF; border:1px solid #E5E7EB; border-radius:12px; padding:1.25rem 1.3rem; }
.result .lbl { font-size:.72rem; letter-spacing:.09em; text-transform:uppercase; color:#6B7280; font-weight:600; }
.result .val { font-size:3rem; font-weight:700; letter-spacing:-0.02em; color:#111827; line-height:1.1; margin:.25rem 0 .7rem; }
.result .track { position:relative; height:8px; background:#EEF0F3; border-radius:99px; }
.result .fill { height:8px; border-radius:99px; }
.result .mark { position:absolute; top:-4px; width:2px; height:16px; background:#111827; opacity:.55; }
.result .scale { display:flex; justify-content:space-between; font-size:.7rem; color:#9CA3AF; margin:.35rem 0 .9rem; }
.result .chip { display:inline-block; font-size:.78rem; font-weight:600; padding:.22rem .65rem; border-radius:99px; }
.result .verdict { font-size:1.02rem; font-weight:600; color:#111827; margin:.8rem 0 .25rem; }
.result .note { font-size:.86rem; color:#4B5563; line-height:1.5; margin:0; }
.result.empty .val { color:#D1D5DB; }

[data-testid="stMetric"] { background:#fff; border:1px solid #E5E7EB; border-radius:10px; padding:.8rem 1rem; }
[data-testid="stMetricLabel"] p { font-size:.78rem; color:#6B7280; }
.stApp p.small-note, .small-note { font-size:.8rem !important; color:#6B7280 !important; line-height:1.45; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("model_retur.joblib")


@st.cache_data
def load_config():
    with open("app_config.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_importance():
    return pd.read_csv("feature_importance.csv")


@st.cache_data
def load_info():
    try:
        with open("model_info.json", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


model = load_model()
cfg = load_config()
cat, num = cfg["categorical"], cfg["numeric"]
imp = load_importance()
info = load_info()

FEATURE_LABEL = {
    "support_contact_count": "Kontak ke layanan dukungan",
    "survey_satisfaction_score": "Skor kepuasan survei",
    "order_amount_hike_pct": "Kenaikan nilai pesanan",
    "customer_rating": "Rating pelanggan",
    "order_date": "Tanggal pemesanan",
    "order_priority": "Prioritas pesanan",
    "preferred_contact_channel": "Saluran komunikasi",
    "estimated_monthly_spend_usd": "Belanja bulanan",
    "warehouse_processing_hours": "Lama proses gudang",
    "product_weight_kg": "Berat produk",
    "locker_distance_km": "Jarak ke loker",
    "product_category": "Kategori produk",
    "customer_city": "Kota pelanggan",
    "customer_segment": "Segmen pelanggan",
    "payment_method": "Metode pembayaran",
    "shipping_method": "Metode pengiriman",
    "delivery_status": "Status pengiriman",
    "package_size": "Ukuran paket",
    "account_age_months": "Usia akun",
    "order_value_band": "Rentang nilai pesanan",
    "promised_delivery_days": "Janji lama pengiriman",
    "delivery_attempts": "Percobaan pengiriman",
    "product_certification": "Sertifikasi produk",
}

FEATURE_DESC = {
    "support_contact_count": "Berapa kali pelanggan menghubungi layanan dukungan untuk pesanan ini.",
    "survey_satisfaction_score": "Skor kepuasan pelanggan dari survei (0-10).",
    "order_amount_hike_pct": "Persentase kenaikan nilai pesanan.",
    "customer_rating": "Rating pelanggan terhadap pesanan (1-5).",
    "order_date": "Tanggal pemesanan; dipakai sebagai bulan dan hari dalam minggu.",
    "order_priority": "Tingkat prioritas pesanan.",
    "preferred_contact_channel": "Saluran komunikasi yang dipilih pelanggan.",
    "estimated_monthly_spend_usd": "Perkiraan belanja bulanan pelanggan (USD).",
    "warehouse_processing_hours": "Lama pemrosesan pesanan di gudang (jam).",
    "product_weight_kg": "Berat produk (kg).",
    "locker_distance_km": "Jarak pelanggan ke loker pengambilan paket (km).",
    "product_category": "Kategori produk yang dipesan.",
}

INT_FIELDS = {"support_contact_count", "customer_rating", "promised_delivery_days", "delivery_attempts"}
EXAMPLES = {
    "tinggi": {"support_contact_count": 5, "survey_satisfaction_score": 2.5,
               "order_amount_hike_pct": 5.0, "customer_rating": 2},
    "rendah": {"support_contact_count": 0, "survey_satisfaction_score": 9.0,
               "order_amount_hike_pct": 20.0, "customer_rating": 5},
}


def fill_example(name):
    for k, v in EXAMPLES[name].items():
        lo, hi = np.floor(num[k]["min"]), np.ceil(num[k]["max"])
        v = min(max(v, lo), hi)
        st.session_state[k] = int(v) if k in INT_FIELDS else float(v)


def label(x):
    return str(x).replace("_", " ").title() if isinstance(x, str) else x


def pick(name, text, options, container=st):
    return container.selectbox(text, options, format_func=label, key=name)


def number(name, text, container=st, integer=False, step=None, help=None):
    s = num[name]
    lo, hi, med = s["min"], s["max"], s["median"]
    if integer:
        return container.number_input(text, min_value=int(np.floor(lo)), max_value=int(np.ceil(hi)),
                                      value=int(round(med)), step=1, key=name, help=help)
    return container.number_input(text, min_value=float(np.floor(lo)), max_value=float(np.ceil(hi)),
                                  value=float(round(med, 1)), step=step or 0.1, key=name, help=help)


def result_card(proba=None):
    if proba is None:
        return ("<div class='result empty'><div class='lbl'>Probabilitas pengajuan retur</div>"
                "<div class='val'>--</div>"
                "<p class='note'>Isi data pesanan di sebelah kiri, lalu klik <b>Hitung prediksi</b>.</p></div>")
    if proba >= 0.5:
        band, fg, bg, bar = "Risiko tinggi", "#B42318", "#FEF3F2", "#D92D20"
        verdict = "Diprediksi diajukan retur"
        note = ("Pesanan ini layak diprioritaskan: cek kualitas dan kelengkapan barang sebelum dikirim, "
                "atau konfirmasi ulang ke pelanggan.")
    elif proba >= 0.3:
        band, fg, bg, bar = "Risiko sedang", "#B54708", "#FFFAEB", "#F79009"
        verdict = "Diprediksi tidak diretur"
        note = "Probabilitasnya mendekati ambang keputusan 50%, jadi pesanan ini sebaiknya tetap dipantau."
    else:
        band, fg, bg, bar = "Risiko rendah", "#067647", "#ECFDF3", "#12B76A"
        verdict = "Diprediksi tidak diretur"
        note = "Tidak ada indikasi kuat retur. Pesanan dapat diproses seperti biasa."
    w = f"{proba * 100:.1f}"
    return (f"<div class='result'><div class='lbl'>Probabilitas pengajuan retur</div>"
            f"<div class='val'>{w}%</div>"
            f"<div class='track'><div class='fill' style='width:{w}%;background:{bar}'></div>"
            f"<div class='mark' style='left:50%'></div></div>"
            f"<div class='scale'><span>0%</span><span>ambang 50%</span><span>100%</span></div>"
            f"<span class='chip' style='color:{fg};background:{bg}'>{band}</span>"
            f"<div class='verdict'>{verdict}</div><p class='note'>{note}</p></div>")


# ---------------------------------------------------------------- header
meta = ""
if info:
    meta = f"Model Random Forest &nbsp;|&nbsp; F1 {info['f1']:.2f} &nbsp;|&nbsp; Recall {info['recall']:.2f}"
st.markdown(
    f"<div class='topbar'><div><div class='brand'>Capstone Data Science &middot; Bimbingan Karir UDINUS</div>"
    f"<div class='title'>Prediksi Pengajuan Retur Pesanan</div></div><div class='meta'>{meta}</div></div>",
    unsafe_allow_html=True)

tab_pred, tab_model = st.tabs(["Prediksi", "Model dan metode"])

# ---------------------------------------------------------------- tab prediksi
with tab_pred:
    col_form, col_res = st.columns([2.15, 1], gap="large")

    with col_form:
        b1, b2, b3 = st.columns([1, 1, 2])
        b1.button("Contoh risiko tinggi", on_click=fill_example, args=("tinggi",), use_container_width=True)
        b2.button("Contoh risiko rendah", on_click=fill_example, args=("rendah",), use_container_width=True)

        with st.form("form_prediksi", border=False):
            with st.container(border=True):
                st.markdown("<div class='sect'>Pelanggan</div>", unsafe_allow_html=True)
                a1, a2, a3 = st.columns(3)
                customer_city = pick("customer_city", "Kota", cat["customer_city"], a1)
                customer_segment = pick("customer_segment", "Segmen", cat["customer_segment"], a2)
                preferred_contact_channel = pick("preferred_contact_channel", "Saluran komunikasi",
                                                 cat["preferred_contact_channel"], a3)
                account_age_months = number("account_age_months", "Usia akun (bulan)", a1, integer=True,
                                            help="Angka 21 berarti lebih dari 20 bulan.")
                estimated_monthly_spend_usd = number("estimated_monthly_spend_usd", "Belanja bulanan (USD)", a2, step=1.0)

            with st.container(border=True):
                st.markdown("<div class='sect'>Produk</div>", unsafe_allow_html=True)
                p1, p2, p3, p4 = st.columns(4)
                product_category = pick("product_category", "Kategori", cat["product_category"], p1)
                package_size = pick("package_size", "Ukuran paket", cat["package_size"], p2)
                product_weight_kg = number("product_weight_kg", "Berat (kg)", p3)
                product_certification = pick("product_certification", "Sertifikasi",
                                             ["tidak ada"] + cat["product_certification"], p4)

            with st.container(border=True):
                st.markdown("<div class='sect'>Pesanan dan pengiriman</div>", unsafe_allow_html=True)
                o1, o2, o3 = st.columns(3)
                order_date = o1.date_input("Tanggal pemesanan", value=dt.date(2026, 6, 15), key="order_date")
                order_priority = pick("order_priority", "Prioritas", cat["order_priority"], o2)
                order_value_band = pick("order_value_band", "Rentang nilai pesanan", cat["order_value_band"], o3)
                payment_method = pick("payment_method", "Metode pembayaran", cat["payment_method"], o1)
                shipping_method = pick("shipping_method", "Metode pengiriman", cat["shipping_method"], o2)
                delivery_status = pick("delivery_status", "Status pengiriman", cat["delivery_status"], o3)
                promised_delivery_days = number("promised_delivery_days", "Janji pengiriman (hari)", o1, integer=True)
                delivery_attempts = number("delivery_attempts", "Percobaan pengiriman", o2, integer=True)
                warehouse_processing_hours = o3.number_input(
                    "Proses gudang (jam)", min_value=0.0, max_value=5000.0, step=0.5,
                    value=float(round(num["warehouse_processing_hours"]["median"], 1)),
                    key="warehouse_processing_hours")

            with st.container(border=True):
                st.markdown("<div class='sect'>Interaksi dan kepuasan</div>", unsafe_allow_html=True)
                i1, i2, i3 = st.columns(3)
                support_contact_count = number("support_contact_count", "Kontak ke layanan dukungan", i1, integer=True)
                survey_satisfaction_score = number("survey_satisfaction_score", "Skor kepuasan survei (0-10)", i2)
                customer_rating = number("customer_rating", "Rating pelanggan (1-5)", i3, integer=True)
                order_amount_hike_pct = number("order_amount_hike_pct", "Kenaikan nilai pesanan (%)", i1)
                locker_distance_km = number("locker_distance_km", "Jarak ke loker (km)", i2)

            submitted = st.form_submit_button("Hitung prediksi", type="primary", use_container_width=True)

    with col_res:
        st.markdown("<div class='result-anchor'></div><div class='sect'>Hasil</div>", unsafe_allow_html=True)
        if submitted:
            row = {
                "customer_city": customer_city,
                "product_weight_kg": product_weight_kg,
                "customer_segment": customer_segment,
                "order_priority": order_priority,
                "delivery_status": delivery_status,
                "package_size": package_size,
                "product_category": product_category,
                "account_age_months": account_age_months,
                "order_value_band": order_value_band,
                "payment_method": payment_method,
                "promised_delivery_days": promised_delivery_days,
                "warehouse_processing_hours": warehouse_processing_hours,
                "order_date": f"{order_date.month}/{order_date.day}/{order_date.year}",
                "shipping_method": shipping_method,
                "customer_rating": customer_rating,
                "delivery_attempts": delivery_attempts,
                "survey_satisfaction_score": survey_satisfaction_score,
                "order_amount_hike_pct": order_amount_hike_pct,
                "support_contact_count": support_contact_count,
                "locker_distance_km": locker_distance_km,
                "preferred_contact_channel": preferred_contact_channel,
                "estimated_monthly_spend_usd": estimated_monthly_spend_usd,
                "product_certification": np.nan if product_certification == "tidak ada" else product_certification,
            }
            X_new = pd.DataFrame([row])[cfg["features"]]
            proba = float(model.predict_proba(X_new)[0, 1])
            st.markdown(result_card(proba), unsafe_allow_html=True)
            with st.expander("Data yang dikirim ke model"):
                st.dataframe(X_new.T.rename(columns={0: "nilai"}).astype(str))
        else:
            st.markdown(result_card(None), unsafe_allow_html=True)
        st.markdown("<p class='small-note' style='margin-top:.8rem'>Ambang keputusan model 50%. "
                    "Hasil ini adalah estimasi statistik dari data historis, bukan kepastian.</p>",
                    unsafe_allow_html=True)

# ---------------------------------------------------------------- tab model
with tab_model:
    if info:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{info['accuracy']:.3f}")
        m2.metric("Precision", f"{info['precision']:.3f}")
        m3.metric("Recall", f"{info['recall']:.3f}")
        m4.metric("F1-score", f"{info['f1']:.3f}")
        st.markdown("<p class='small-note'>Dihitung pada data uji (20% data, 5.000 pesanan) dengan kelas retur sebagai kelas positif.</p>",
                    unsafe_allow_html=True)

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown("<div class='sect'>Fitur yang paling berpengaruh</div>", unsafe_allow_html=True)
        top = imp[imp["importance"] > 0].head(10).iloc[::-1]
        names = [FEATURE_LABEL.get(f, f) for f in top["fitur"]]
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.barh(names, top["importance"], color=ACCENT, height=0.62)
        for y_pos, v in enumerate(top["importance"]):
            ax.text(v + top["importance"].max() * 0.015, y_pos, f"{v:.3f}", va="center", fontsize=8, color="#374151")
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#D1D5DB")
        ax.tick_params(axis="y", length=0, labelsize=9, colors="#374151")
        ax.tick_params(axis="x", labelsize=8, colors="#6B7280")
        ax.set_xlabel("Penurunan F1 saat fitur diacak (permutation importance)", fontsize=8, color="#6B7280")
        ax.set_xlim(0, top["importance"].max() * 1.15)
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", transparent=True, dpi=200, bbox_inches="tight")
        plt.close(fig)
        st.image(buf)

    with right:
        st.markdown("<div class='sect'>Metode singkat</div>", unsafe_allow_html=True)
        st.markdown(
            "1. Data 25.000 pesanan; target `return_requested` (25% retur, 75% tidak).\n"
            "2. Pembersihan: placeholder, penulisan kategori, nilai di luar rentang, dan format kolom.\n"
            "3. `return_reason` dan `order_id` dibuang karena berisiko data leakage.\n"
            "4. Outlier, imputasi, scaling dan encoding dipelajari hanya dari data latih (Pipeline).\n"
            "5. Ketidakseimbangan kelas ditangani dengan `class_weight='balanced'`.\n"
            "6. Model: Random Forest, hasil tuning dengan Stratified K-Fold dan skor F1.")
        st.markdown("<div class='sect' style='margin-top:1rem'>Keterangan fitur utama</div>", unsafe_allow_html=True)
        tabel = "| Fitur | Keterangan |\n|---|---|\n" + "\n".join(
            f"| {FEATURE_LABEL[k]} | {v} |" for k, v in FEATURE_DESC.items())
        st.markdown(tabel)
