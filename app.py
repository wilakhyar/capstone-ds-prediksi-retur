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
st.set_page_config(page_title="Prediksi Retur Pesanan", page_icon="📦", layout="wide")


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

FEATURE_DESC = {
    "support_contact_count": "Jumlah kontak pelanggan ke layanan dukungan",
    "survey_satisfaction_score": "Skor kepuasan pelanggan dari survei",
    "order_amount_hike_pct": "Persentase kenaikan nilai pesanan",
    "customer_rating": "Rating pelanggan terhadap pesanan (1-5)",
    "order_date": "Tanggal pemesanan (bulan dan hari dalam minggu)",
    "order_priority": "Tingkat prioritas pesanan",
    "preferred_contact_channel": "Saluran komunikasi yang dipilih pelanggan",
    "estimated_monthly_spend_usd": "Estimasi pengeluaran belanja bulanan (USD)",
    "warehouse_processing_hours": "Lama pemrosesan pesanan di gudang (jam)",
    "product_weight_kg": "Berat produk (kg)",
    "locker_distance_km": "Jarak pelanggan ke loker pengambilan (km)",
    "product_category": "Kategori produk yang dipesan",
}


def label(x):
    return str(x).replace("_", " ").title() if isinstance(x, str) else x


def pick(name, text, options, container=st, index=0):
    return container.selectbox(text, options, index=index, format_func=label, key=name)


def number(name, text, container=st, integer=False, step=None):
    s = num[name]
    lo, hi, med = s["min"], s["max"], s["median"]
    if integer:
        return container.number_input(text, min_value=int(np.floor(lo)), max_value=int(np.ceil(hi)),
                                      value=int(round(med)), step=1, key=name)
    return container.number_input(text, min_value=float(np.floor(lo)), max_value=float(np.ceil(hi)),
                                  value=float(round(med, 1)), step=step or 0.1, key=name)


st.title("📦 Prediksi Pengajuan Retur Pesanan")
st.caption("Capstone Project Bimbingan Karir Data Science - model Random Forest (hasil hyperparameter tuning)")

tab_pred, tab_model = st.tabs(["Prediksi", "Tentang model"])

with tab_pred:
    st.write("Isi data pesanan di bawah ini, lalu klik **Prediksi** untuk melihat kemungkinan pesanan diajukan retur.")
    with st.form("form_prediksi"):
        c1, c2, c3 = st.columns(3)

        c1.subheader("Pelanggan dan produk")
        customer_city = pick("customer_city", "Kota pelanggan", cat["customer_city"], c1)
        customer_segment = pick("customer_segment", "Segmen pelanggan", cat["customer_segment"], c1)
        product_category = pick("product_category", "Kategori produk", cat["product_category"], c1)
        package_size = pick("package_size", "Ukuran paket", cat["package_size"], c1)
        product_weight_kg = number("product_weight_kg", "Berat produk (kg)", c1)
        cert_opts = ["tidak ada"] + cat["product_certification"]
        product_certification = pick("product_certification", "Sertifikasi produk", cert_opts, c1)
        account_age_months = number("account_age_months", "Usia akun (bulan, 21 = lebih dari 20)", c1, step=1.0)
        estimated_monthly_spend_usd = number("estimated_monthly_spend_usd", "Estimasi belanja bulanan (USD)", c1, step=1.0)

        c2.subheader("Pesanan dan pengiriman")
        order_date = c2.date_input("Tanggal pemesanan", value=dt.date(2026, 6, 15), key="order_date")
        order_priority = pick("order_priority", "Prioritas pesanan", cat["order_priority"], c2)
        order_value_band = pick("order_value_band", "Rentang nilai pesanan", cat["order_value_band"], c2)
        payment_method = pick("payment_method", "Metode pembayaran", cat["payment_method"], c2)
        shipping_method = pick("shipping_method", "Metode pengiriman", cat["shipping_method"], c2)
        delivery_status = pick("delivery_status", "Status pengiriman", cat["delivery_status"], c2)
        promised_delivery_days = number("promised_delivery_days", "Janji lama pengiriman (hari)", c2, integer=True)
        delivery_attempts = number("delivery_attempts", "Jumlah percobaan pengiriman", c2, integer=True)
        warehouse_processing_hours = c2.number_input("Lama proses gudang (jam)", min_value=0.0, max_value=5000.0,
                                                     value=float(round(num["warehouse_processing_hours"]["median"], 1)),
                                                     step=0.5, key="warehouse_processing_hours")

        c3.subheader("Interaksi dan kepuasan")
        support_contact_count = number("support_contact_count", "Jumlah kontak ke layanan dukungan", c3, integer=True)
        survey_satisfaction_score = number("survey_satisfaction_score", "Skor kepuasan survei (0-10)", c3)
        customer_rating = number("customer_rating", "Rating pelanggan (1-5)", c3, integer=True)
        order_amount_hike_pct = number("order_amount_hike_pct", "Kenaikan nilai pesanan (%)", c3)
        locker_distance_km = number("locker_distance_km", "Jarak ke loker (km)", c3)
        preferred_contact_channel = pick("preferred_contact_channel", "Saluran komunikasi", cat["preferred_contact_channel"], c3)

        submitted = st.form_submit_button("Prediksi", type="primary")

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
        pred = int(model.predict(X_new)[0])

        st.divider()
        r1, r2 = st.columns([1, 2])
        r1.metric("Probabilitas diajukan retur", f"{proba:.1%}")
        r1.progress(min(max(proba, 0.0), 1.0))
        if pred == 1:
            r2.error("### Prediksi: pesanan BERPOTENSI DIRETUR")
            r2.write("Pertimbangkan tindakan pencegahan, misalnya konfirmasi ke pelanggan, "
                     "pengecekan kualitas barang, atau penanganan proaktif oleh layanan pelanggan.")
        else:
            r2.success("### Prediksi: pesanan KEMUNGKINAN TIDAK DIRETUR")
            r2.write("Pesanan dapat diproses seperti biasa.")
        with st.expander("Lihat data yang dikirim ke model"):
            st.dataframe(X_new.T.rename(columns={0: "nilai"}).astype(str))

with tab_model:
    st.subheader("Tentang model")
    st.write("Model memprediksi apakah suatu pesanan e-commerce akan diajukan retur (`return_requested`). "
             "Seluruh pembersihan data (placeholder, kategori, outlier, scaling, encoding) tersimpan di dalam "
             "satu Pipeline bersama model, sehingga data baru diproses dengan cara yang sama seperti data latih. "
             "Kolom `return_reason` dan `order_id` tidak dipakai karena berisiko data leakage.")
    if info:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{info['accuracy']:.3f}")
        m2.metric("Precision", f"{info['precision']:.3f}")
        m3.metric("Recall", f"{info['recall']:.3f}")
        m4.metric("F1-score", f"{info['f1']:.3f}")
        st.caption("Metrik dihitung pada data uji (20% dari data).")

    st.subheader("Fitur yang paling berpengaruh")
    top = imp[imp["importance"] > 0].head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top["fitur"], top["importance"], color="steelblue")
    ax.set_xlabel("Penurunan F1 saat fitur diacak (permutation importance)")
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Penjelasan fitur")
    desc = pd.DataFrame({"Fitur": list(FEATURE_DESC.keys()), "Keterangan": list(FEATURE_DESC.values())})
    st.dataframe(desc, hide_index=True)
