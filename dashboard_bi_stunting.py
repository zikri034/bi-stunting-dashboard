import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

st.set_page_config(
    page_title="Dashboard BI Stunting 38 Provinsi Indonesia & Crosscheck APBN RI",
    page_icon="🇮🇩",
    layout="wide",
)

# ------------------------------------------------------------------------------
# DATA RESMI 38 PROVINSI INDONESIA (FALLBACK TERVERIFIKASI + AUTO-LOAD CSV)
# Sumber: SSGI 2024 Kemenkes, SKI 2023 BKPK, BPS Susenas 2025 & Maret 2026
# ------------------------------------------------------------------------------
DATA_CANDIDATES = [
    "dataset_stunting_38_provinsi_indonesia_clean.csv",
    "Hasil_Simulasi_APBN_38_Provinsi.csv",
    "data/dataset_stunting_38_provinsi_indonesia_clean.csv",
]

EMBEDDED_38_PROVINSI = [
    ("ACEH", 28.6, 29.4, 145736, 82.21, 92.06, 71.15, 12.34),
    ("SUMATERA UTARA", 22.0, 18.9, 316368, 87.47, 93.24, 76.89, 7.10),
    ("SUMATERA BARAT", 24.9, 23.6, 128090, 74.59, 87.26, 63.70, 5.27),
    ("RIAU", 20.1, 13.6, 119559, 91.21, 92.17, 80.22, 6.19),
    ("JAMBI", 17.1, 13.5, 55484, 85.88, 82.46, 68.42, 6.67),
    ("SUMATERA SELATAN", 15.9, 20.3, 117872, 85.50, 86.82, 65.74, 9.50),
    ("BENGKULU", 18.8, 20.2, 34668, 85.75, 70.47, 57.97, 11.83),
    ("LAMPUNG", 15.9, 14.9, 126853, 87.29, 85.13, 68.78, 9.31),
    ("KEP. BANGKA BELITUNG", 20.1, 20.6, 26196, 96.45, 83.54, 33.13, 4.75),
    ("KEP. RIAU", 15.0, 16.8, 29133, 90.96, 94.60, 59.03, 4.09),
    ("DKI JAKARTA", 17.3, 17.6, 128788, 93.98, 99.98, 37.71, 3.96),
    ("JAWA BARAT", 15.9, 21.7, 638171, 76.20, 95.84, 58.46, 6.54),
    ("JAWA TENGAH", 17.1, 20.7, 485759, 87.51, 95.73, 74.74, 9.21),
    ("DI YOGYAKARTA", 17.4, 18.0, 42431, 96.94, 97.33, 88.31, 9.70),
    ("JAWA TIMUR", 14.7, 17.7, 430661, 88.26, 97.30, 76.68, 9.06),
    ("BANTEN", 21.1, 24.0, 209542, 90.71, 96.03, 69.14, 5.38),
    ("BALI", 8.7, 7.2, 27961, 98.20, 98.75, 85.73, 3.44),
    ("NUSA TENGGARA BARAT", 29.8, 24.6, 153627, 88.29, 96.29, 71.49, 11.17),
    ("NUSA TENGGARA TIMUR", 37.0, 37.9, 214084, 80.80, 89.86, 62.27, 17.52),
    ("KALIMANTAN BARAT", 26.8, 24.5, 134328, 88.37, 84.32, 74.26, 5.78),
    ("KALIMANTAN TENGAH", 22.1, 23.5, 54907, 83.14, 80.58, 66.44, 5.09),
    ("KALIMANTAN SELATAN", 22.9, 24.7, 83610, 86.80, 78.27, 63.40, 3.63),
    ("KALIMANTAN TIMUR", 22.2, 22.9, 73275, 92.57, 88.45, 76.87, 5.14),
    ("KALIMANTAN UTARA", 17.6, 17.4, 11532, 86.00, 91.59, 74.86, 5.18),
    ("SULAWESI UTARA", 20.8, 21.3, 42035, 87.72, 94.86, 76.84, 6.32),
    ("SULAWESI TENGAH", 26.1, 27.2, 70943, 79.62, 87.55, 65.19, 10.46),
    ("SULAWESI SELATAN", 23.3, 27.4, 185706, 94.19, 93.25, 78.67, 7.24),
    ("SULAWESI TENGGARA", 26.1, 30.0, 70513, 91.96, 94.91, 80.11, 10.02),
    ("GORONTALO", 23.8, 26.9, 25617, 84.70, 95.95, 75.75, 12.16),
    ("SULAWESI BARAT", 35.4, 30.3, 51932, 85.98, 83.00, 66.28, 10.00),
    ("MALUKU", 28.4, 28.4, 52275, 83.09, 92.83, 69.15, 14.91),
    ("MALUKU UTARA", 23.2, 23.7, 29032, 84.12, 90.01, 74.49, 5.79),
    ("PAPUA BARAT", 24.6, 24.8, 26291, 78.55, 82.95, 59.11, 18.68),
    ("PAPUA BARAT DAYA", 30.5, 31.0, 17385, 79.56, 80.64, 57.76, 16.49),
    ("PAPUA", 24.7, 28.6, 16463, 76.71, 87.70, 58.41, 18.39),
    ("PAPUA SELATAN", 25.7, 25.0, 36859, 65.06, 71.28, 43.88, 18.54),
    ("PAPUA TENGAH", np.nan, 39.4, np.nan, 39.73, 83.21, 30.95, 30.41),
    ("PAPUA PEGUNUNGAN", np.nan, 37.3, np.nan, 16.34, 32.89, 9.53, 26.34),
]

FEAT_COLS = [
    "Sanitasi_Layak_Pct",
    "Air_Minum_Layak_Pct",
    "Hunian_Layak_Pct",
    "Penduduk_Miskin_Pct",
]

FEAT_LABELS = {
    "Penduduk_Miskin_Pct": "Penduduk Miskin (%)",
    "Sanitasi_Layak_Pct": "Akses Sanitasi Layak (%)",
    "Air_Minum_Layak_Pct": "Akses Air Minum Layak (%)",
    "Hunian_Layak_Pct": "Akses Hunian Layak (%)",
}

ZONA_COLORS = {
    "Zona Merah (>=20%)": "#DC2626",
    "Zona Kuning (14,4-19,9%)": "#F59E0B",
    "Zona Hijau (<14,4%)": "#0F766E",
    "Belum Tersedia di SSGI 2024": "#64748B",
}


def prepare_dataframe(df_in: pd.DataFrame) -> pd.DataFrame:
    df = df_in.copy()
    num_cols = [
        "Prevalensi_Stunting_2024_Pct",
        "Prevalensi_Stunting_2023_Pct",
        "Jumlah_Balita_Estimasi",
        "Jumlah_Balita_Stunting_2024",
        "Sanitasi_Layak_Pct",
        "Air_Minum_Layak_Pct",
        "Hunian_Layak_Pct",
        "Penduduk_Miskin_Pct",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")

    if "Jumlah_Balita_Stunting_2024" not in df.columns and "Estimasi_Balita_Stunted" in df.columns:
        df["Jumlah_Balita_Stunting_2024"] = pd.to_numeric(df["Estimasi_Balita_Stunted"], errors="coerce")

    if "Jumlah_Balita_Estimasi" not in df.columns:
        df["Jumlah_Balita_Estimasi"] = np.where(
            df["Prevalensi_Stunting_2024_Pct"] > 0,
            np.round(df["Jumlah_Balita_Stunting_2024"] / (df["Prevalensi_Stunting_2024_Pct"] / 100.0)),
            np.nan,
        )

    df["Delta_Stunting_23_24"] = (df["Prevalensi_Stunting_2024_Pct"] - df["Prevalensi_Stunting_2023_Pct"]).round(2)

    def assign_zona(val):
        if pd.isna(val):
            return "Belum Tersedia di SSGI 2024"
        if val < 14.4:
            return "Zona Hijau (<14,4%)"
        if val < 20.0:
            return "Zona Kuning (14,4-19,9%)"
        return "Zona Merah (>=20%)"

    df["Zona_Prioritas"] = df["Prevalensi_Stunting_2024_Pct"].apply(assign_zona)
    df["is_prioritas_tinggi"] = np.where(
        df["Prevalensi_Stunting_2024_Pct"].isna(),
        np.nan,
        (df["Prevalensi_Stunting_2024_Pct"] >= 20.0).astype(int),
    )
    return df


@st.cache_data
def load_default_dataset():
    found = next((p for p in DATA_CANDIDATES if os.path.exists(p)), None)
    if found is not None:
        df_raw = pd.read_csv(found)
        return prepare_dataframe(df_raw), f"File lokal: `{found}`"

    rows = []
    for prov, s24, s23, balita_stunt, san, air, hun, miskin in EMBEDDED_38_PROVINSI:
        balita_est = round(balita_stunt / (s24 / 100.0)) if pd.notna(s24) and pd.notna(balita_stunt) else np.nan
        rows.append(
            {
                "Provinsi": prov,
                "Prevalensi_Stunting_2024_Pct": s24,
                "Prevalensi_Stunting_2023_Pct": s23,
                "Jumlah_Balita_Estimasi": balita_est,
                "Jumlah_Balita_Stunting_2024": balita_stunt,
                "Sanitasi_Layak_Pct": san,
                "Air_Minum_Layak_Pct": air,
                "Hunian_Layak_Pct": hun,
                "Penduduk_Miskin_Pct": miskin,
            }
        )
    return prepare_dataframe(pd.DataFrame(rows)), "Dataset terverifikasi bawaan (38 Provinsi Indonesia)"


@st.cache_resource
def train_models_36_prov(df_ml: pd.DataFrame):
    X = df_ml[FEAT_COLS].copy()
    y = df_ml["is_prioritas_tinggi"].astype(int).copy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model_defs = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=4, class_weight="balanced", random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=60, max_depth=3, learning_rate=0.08, eval_metric="logloss", random_state=42
        ),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", random_state=42)
        ),
    }

    perf_rows = []
    for name, mdl in model_defs.items():
        yp = cross_val_predict(mdl, X, y, cv=cv)
        ypr = cross_val_predict(mdl, X, y, cv=cv, method="predict_proba")[:, 1]
        perf_rows.append(
            {
                "Model": name,
                "Accuracy": round(accuracy_score(y, yp), 4),
                "Precision": round(precision_score(y, yp, zero_division=0), 4),
                "Recall": round(recall_score(y, yp, zero_division=0), 4),
                "F1-Score": round(f1_score(y, yp, zero_division=0), 4),
                "ROC-AUC": round(roc_auc_score(y, ypr), 4),
            }
        )

    perf_df = pd.DataFrame(perf_rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)

    rf_fit = model_defs["Random Forest"].fit(X, y)
    xgb_fit = model_defs["XGBoost"].fit(X, y)
    return perf_df, rf_fit, xgb_fit


# ------------------------------------------------------------------------------
# SIDEBAR: SUMBER DATA & FILTER GLOBAL
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🇮🇩 Kontrol Dashboard BI")
    uploaded_csv = st.file_uploader(
        "Unggah CSV 38 Provinsi (opsional)",
        type=["csv"],
        help="Biarkan kosong untuk langsung menggunakan dataset resmi 38 provinsi Indonesia (SSGI 2024, SKI 2023, BPS 2025/2026).",
    )
    if uploaded_csv is not None:
        df_all = prepare_dataframe(pd.read_csv(uploaded_csv))
        source_label = f"Unggahan pengguna: `{uploaded_csv.name}`"
    else:
        df_all, source_label = load_default_dataset()

    st.caption(f"Sumber aktif: {source_label}")
    st.markdown("---")
    zona_filter = st.multiselect(
        "Filter Zona Prioritas (Tab 1 & 2):",
        options=[
            "Zona Merah (>=20%)",
            "Zona Kuning (14,4-19,9%)",
            "Zona Hijau (<14,4%)",
        ],
        default=[
            "Zona Merah (>=20%)",
            "Zona Kuning (14,4-19,9%)",
            "Zona Hijau (<14,4%)",
        ],
    )
    st.markdown("---")
    st.caption(
        "**Sumber Data Resmi:**\n"
        "- Prevalensi & Kasus 2024: SSGI 2024 Kemenkes RI (36 provinsi; Papua Tengah & Papua Pegunungan tidak ditampilkan karena keterbatasan sampel)\n"
        "- Prevalensi 2023: Factsheet SKI 2023 BKPK Kemenkes (38 provinsi)\n"
        "- Determinan Wilayah: BPS Susenas 2025 & Kemiskinan Maret 2026\n"
        "- Standar Biaya: Juknis PMT Lokal Kemenkes 2025 & Pagu DAK Nonfisik Kemenkeu (Rp 8,97 T)"
    )

# Dataset 36 provinsi lengkap SSGI 2024 untuk pemodelan & simulasi APBN
df_36 = df_all.dropna(subset=["Prevalensi_Stunting_2024_Pct"] + FEAT_COLS).copy()
df_filtered = df_36[df_36["Zona_Prioritas"].isin(zona_filter)].copy() if zona_filter else df_36.copy()

perf_df, rf_model, xgb_model = train_models_36_prov(df_36)
df_36["Prob_Zona_Merah_XGB"] = xgb_model.predict_proba(df_36[FEAT_COLS])[:, 1]
df_36["Prob_Zona_Merah_RF"] = rf_model.predict_proba(df_36[FEAT_COLS])[:, 1]

# Hitung KPI default APBN (Juknis PMT Lokal Kemenkes 2025)
BIAYA_HIJAU_DEF, BIAYA_KUNING_DEF, BIAYA_MERAH_DEF = 462_000, 924_000, 2_580_000
PAGU_DAK_DEF = 8.97  # Triliun Rp


def calc_apbn(df_in, b_hijau, b_kuning, b_merah):
    d = df_in.copy()
    d["Biaya_Satuan_BI_Rp"] = d["Zona_Prioritas"].map(
        {
            "Zona Hijau (<14,4%)": float(b_hijau),
            "Zona Kuning (14,4-19,9%)": float(b_kuning),
            "Zona Merah (>=20%)": float(b_merah),
        }
    ).astype(float)
    d["Anggaran_Tanpa_BI_Miliar"] = (d["Jumlah_Balita_Stunting_2024"] * float(b_merah)) / 1e9
    d["Anggaran_Dengan_BI_Miliar"] = (d["Jumlah_Balita_Stunting_2024"] * d["Biaya_Satuan_BI_Rp"]) / 1e9
    tot_tanpa_T = float(d["Anggaran_Tanpa_BI_Miliar"].sum()) / 1000.0
    tot_bi_T = float(d["Anggaran_Dengan_BI_Miliar"].sum()) / 1000.0
    hemat_T = tot_tanpa_T - tot_bi_T
    hemat_pct = (hemat_T / tot_tanpa_T * 100.0) if tot_tanpa_T > 0 else 0.0
    return d, tot_tanpa_T, tot_bi_T, hemat_T, hemat_pct


df_apbn_def, tot_tanpa_def, tot_bi_def, hemat_def, hemat_pct_def = calc_apbn(
    df_36, BIAYA_HIJAU_DEF, BIAYA_KUNING_DEF, BIAYA_MERAH_DEF
)

# ------------------------------------------------------------------------------
# HEADER & 4 KPI CARDS UTAMA
# ------------------------------------------------------------------------------
st.title("Dashboard Business Intelligence: Stunting 38 Provinsi Indonesia & Crosscheck APBN RI")
st.caption(
    "Empat Pilar BI (Deskriptif · Diagnostik · Prediktif · Preskriptif) — "
    "Berbasis Data Resmi SSGI 2024 Kemenkes, SKI 2023 BKPK, BPS 2025/2026, dan Pagu DAK Nonfisik APBN Kemenkeu"
)

k1, k2, k3, k4 = st.columns(4)
tot_balita_36 = int(df_36["Jumlah_Balita_Stunting_2024"].sum())
n_merah = int((df_36["Zona_Prioritas"] == "Zona Merah (>=20%)").sum())
balita_merah_jt = df_36.loc[df_36["Zona_Prioritas"] == "Zona Merah (>=20%)", "Jumlah_Balita_Stunting_2024"].sum() / 1e6

k1.metric("Total Balita Stunting (36 Prov)", f"{tot_balita_36:,}", "38 Prov Terdata (36 SSGI 2024)")
k2.metric("Prevalensi Nasional SSGI 2024", "19,80%", "-1,7 pp vs SKI 2023 (21,5%)", delta_color="inverse")
k3.metric("Provinsi Zona Merah (>=20%)", f"{n_merah} Provinsi", f"{balita_merah_jt:.2f} juta balita (51,7%)")
k4.metric(
    "Penghematan Anggaran (BI)",
    f"Rp {hemat_def:.2f} T",
    f"-{hemat_pct_def:.1f}% | {tot_bi_def / PAGU_DAK_DEF * 100:.1f}% Pagu DAK Nonfisik",
    delta_color="inverse",
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Deskriptif (Profil 38 Provinsi)",
        "2. Diagnostik (Determinan BPS)",
        "3. Prediktif & Skrining Wilayah Live",
        "4. Preskriptif & Crosscheck APBN RI",
    ]
)

# ==============================================================================
# TAB 1: DESKRIPTIF
# ==============================================================================
with tab1:
    st.subheader("Profil Prevalensi Stunting, Tren 2023–2024, dan Beban Absolut per Provinsi")

    col_a, col_b = st.columns([1.25, 1])
    with col_a:
        df_rank = df_filtered.sort_values("Prevalensi_Stunting_2024_Pct", ascending=True)
        fig_rank = px.bar(
            df_rank,
            x="Prevalensi_Stunting_2024_Pct",
            y="Provinsi",
            color="Zona_Prioritas",
            color_discrete_map=ZONA_COLORS,
            orientation="h",
            hover_data={
                "Prevalensi_Stunting_2023_Pct": True,
                "Delta_Stunting_23_24": True,
                "Jumlah_Balita_Stunting_2024": ":,",
                "Penduduk_Miskin_Pct": True,
                "Sanitasi_Layak_Pct": True,
            },
            labels={
                "Prevalensi_Stunting_2024_Pct": "Prevalensi Stunting SSGI 2024 (%)",
                "Provinsi": "",
                "Zona_Prioritas": "Zona Prioritas",
            },
            title="Peringkat Prevalensi Stunting Provinsi (SSGI 2024)",
            height=max(460, len(df_rank) * 20),
        )
        fig_rank.add_vline(x=19.8, line_dash="dash", line_color="#E2E8F0", annotation_text="Nasional 19,8%")
        fig_rank.add_vline(x=14.4, line_dash="dot", line_color="#14B8A6", annotation_text="RPJPN 2029 (14,4%)")
        fig_rank.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig_rank, use_container_width=True)

    with col_b:
        top10_abs = df_filtered.sort_values("Jumlah_Balita_Stunting_2024", ascending=False).head(10).sort_values(
            "Jumlah_Balita_Stunting_2024", ascending=True
        )
        fig_abs = px.bar(
            top10_abs,
            x="Jumlah_Balita_Stunting_2024",
            y="Provinsi",
            color="Zona_Prioritas",
            color_discrete_map=ZONA_COLORS,
            orientation="h",
            text=top10_abs["Jumlah_Balita_Stunting_2024"].apply(lambda v: f"{int(v):,}"),
            labels={"Jumlah_Balita_Stunting_2024": "Jumlah Balita Stunting (Jiwa)", "Provinsi": ""},
            title="Top 10 Beban Absolut Balita Stunting (6 Prov = 52,0% Nasional)",
            height=420,
        )
        fig_abs.update_traces(textposition="outside")
        fig_abs.update_layout(showlegend=False, xaxis=dict(range=[0, top10_abs["Jumlah_Balita_Stunting_2024"].max() * 1.22]))
        st.plotly_chart(fig_abs, use_container_width=True)

        # Perubahan 2023 -> 2024 (Top 6 Penurunan & Top 6 Kenaikan)
        df_chg = pd.concat(
            [
                df_filtered.sort_values("Delta_Stunting_23_24").head(6),
                df_filtered.sort_values("Delta_Stunting_23_24", ascending=False).head(6),
            ]
        ).drop_duplicates(subset=["Provinsi"]).sort_values("Delta_Stunting_23_24")
        df_chg["Arah"] = np.where(df_chg["Delta_Stunting_23_24"] < 0, "Menurun (Membaik)", "Meningkat (Waspada)")
        fig_chg = px.bar(
            df_chg,
            x="Delta_Stunting_23_24",
            y="Provinsi",
            color="Arah",
            color_discrete_map={"Menurun (Membaik)": "#0F766E", "Meningkat (Waspada)": "#DC2626"},
            orientation="h",
            text=df_chg["Delta_Stunting_23_24"].apply(lambda v: f"{v:+.1f} pp"),
            labels={"Delta_Stunting_23_24": "Perubahan 2023 → 2024 (poin persen)", "Provinsi": ""},
            title="Dinamika SKI 2023 → SSGI 2024 (Penurunan & Kenaikan Terbesar)",
            height=400,
        )
        fig_chg.add_vline(x=0, line_color="#94A3B8")
        fig_chg.update_traces(textposition="outside")
        fig_chg.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig_chg, use_container_width=True)

    st.info(
        "**Catatan Cakupan 38 Provinsi:** Papua Tengah (SKI 2023: **39,4%**; Kemiskinan Maret 2026: **30,41%**; Sanitasi: **39,73%**) "
        "dan Papua Pegunungan (SKI 2023: **37,3%**; Kemiskinan: **26,34%**; Sanitasi: **16,34%**) tidak ditampilkan pada tabel provinsi SSGI 2024 "
        "akibat keterbatasan sampel representatif, namun tetap dicatat utuh pada tabel 38 provinsi di bawah dan menjadi prioritas cadangan anggaran."
    )

    with st.expander("Lihat Tabel Lengkap 38 Provinsi Indonesia (Siap Unduh CSV)", expanded=False):
        st.dataframe(df_all, use_container_width=True, hide_index=True)
        st.download_button(
            "Unduh Dataset 38 Provinsi (CSV)",
            data=df_all.to_csv(index=False).encode("utf-8"),
            file_name="dataset_stunting_38_provinsi_indonesia_clean.csv",
            mime="text/csv",
        )

# ==============================================================================
# TAB 2: DIAGNOSTIK
# ==============================================================================
with tab2:
    st.subheader("Analisis Diagnostik: Korelasi & Perbandingan Determinan Wilayah BPS")

    c_sel1, c_sel2 = st.columns([1.2, 1])
    with c_sel1:
        selected_feat = st.selectbox(
            "Pilih Indikator Determinan Wilayah BPS:",
            options=list(FEAT_LABELS.keys()),
            format_func=lambda k: FEAT_LABELS[k],
        )

    rho_val, p_val = stats.spearmanr(df_filtered[selected_feat], df_filtered["Prevalensi_Stunting_2024_Pct"])
    sig_text = (
        "Sangat Signifikan (p < 0,001)"
        if p_val < 0.001
        else ("Signifikan (p < 0,05)" if p_val < 0.05 else ("Signifikan Marginal (p < 0,10)" if p_val < 0.10 else "Tidak Signifikan"))
    )

    d1, d2 = st.columns(2)
    with d1:
        fig_sc = px.scatter(
            df_filtered,
            x=selected_feat,
            y="Prevalensi_Stunting_2024_Pct",
            color="Zona_Prioritas",
            color_discrete_map=ZONA_COLORS,
            size="Jumlah_Balita_Stunting_2024",
            hover_name="Provinsi",
            hover_data={"Jumlah_Balita_Stunting_2024": ":,", "Prevalensi_Stunting_2023_Pct": True},
            labels={
                selected_feat: FEAT_LABELS[selected_feat],
                "Prevalensi_Stunting_2024_Pct": "Prevalensi Stunting 2024 (%)",
            },
            title=f"{FEAT_LABELS[selected_feat]} vs Stunting 2024 (Spearman ρ = {rho_val:+.3f}, p = {p_val:.4f} — {sig_text})",
            height=430,
        )
        # Tambahkan garis regresi linear
        x_arr = df_filtered[selected_feat].values
        y_arr = df_filtered["Prevalensi_Stunting_2024_Pct"].values
        if len(x_arr) >= 2:
            m_slope, b_int = np.polyfit(x_arr, y_arr, 1)
            x_line = np.linspace(x_arr.min(), x_arr.max(), 50)
            fig_sc.add_trace(
                go.Scatter(
                    x=x_line,
                    y=m_slope * x_line + b_int,
                    mode="lines",
                    name="Garis Tren",
                    line=dict(color="#94A3B8", dash="dash"),
                )
            )
        fig_sc.add_hline(y=20.0, line_dash="dot", line_color="#DC2626", annotation_text="Ambang Zona Merah (20%)")
        st.plotly_chart(fig_sc, use_container_width=True)

    with d2:
        df_box = df_36.copy()
        df_box["Kelompok"] = df_box["is_prioritas_tinggi"].map({0: "Non-Merah (<20%)", 1: "Zona Merah (>=20%)"})
        fig_box = px.box(
            df_box,
            x="Kelompok",
            y=selected_feat,
            color="Kelompok",
            points="all",
            hover_name="Provinsi",
            category_orders={"Kelompok": ["Non-Merah (<20%)", "Zona Merah (>=20%)"]},
            color_discrete_map={"Non-Merah (<20%)": "#0F766E", "Zona Merah (>=20%)": "#DC2626"},
            labels={selected_feat: FEAT_LABELS[selected_feat], "Kelompok": ""},
            title=f"Perbandingan {FEAT_LABELS[selected_feat]}: Non-Merah vs Zona Merah (N = 36)",
            height=430,
        )
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    st.markdown("#### Heatmap Korelasi Spearman Antarindikator Wilayah BPS & Stunting 2024")
    corr_cols = ["Prevalensi_Stunting_2024_Pct", "Penduduk_Miskin_Pct", "Sanitasi_Layak_Pct", "Air_Minum_Layak_Pct", "Hunian_Layak_Pct"]
    corr_mat = df_36[corr_cols].corr(method="spearman").round(2)
    fig_hm = px.imshow(
        corr_mat,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        height=390,
    )
    st.plotly_chart(fig_hm, use_container_width=True)

# ==============================================================================
# TAB 3: PREDIKTIF & SKRINING WILAYAH LIVE
# ==============================================================================
with tab3:
    st.subheader("Evaluasi Model Klasifikasi Zona Merah (5-Fold Stratified CV) & Simulator Risiko Wilayah")

    p_col1, p_col2 = st.columns([1.1, 1])
    with p_col1:
        st.markdown("**Perbandingan Performa 3 Model (N = 36 Provinsi, 4 Fitur Determinan BPS)**")
        st.dataframe(perf_df, use_container_width=True, hide_index=True)

        df_m = perf_df.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            var_name="Metrik",
            value_name="Skor",
        )
        fig_perf = px.bar(
            df_m,
            x="Metrik",
            y="Skor",
            color="Model",
            barmode="group",
            text=df_m["Skor"].apply(lambda v: f"{v:.2f}"),
            color_discrete_map={
                "Random Forest": "#0F766E",
                "XGBoost": "#D97706",
                "Logistic Regression": "#64748B",
            },
            height=340,
        )
        fig_perf.update_traces(textposition="outside")
        fig_perf.update_layout(yaxis=dict(range=[0, 0.95]))
        st.plotly_chart(fig_perf, use_container_width=True)

    with p_col2:
        imp_df = pd.DataFrame(
            {
                "Fitur": [FEAT_LABELS[c] for c in FEAT_COLS],
                "Random Forest": rf_model.feature_importances_,
                "XGBoost": xgb_model.feature_importances_,
            }
        ).sort_values("Random Forest", ascending=True)
        fig_imp = px.bar(
            imp_df.melt(id_vars="Fitur", var_name="Model", value_name="Importance"),
            x="Importance",
            y="Fitur",
            color="Model",
            barmode="group",
            orientation="h",
            color_discrete_map={"Random Forest": "#0F766E", "XGBoost": "#D97706"},
            title="Kontribusi Fitur Pendorong Zona Merah (Feature Importance)",
            height=430,
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("---")
    st.markdown("### Simulator Skrining Risiko Wilayah Live (What-If Policy Simulator)")
    st.caption(
        "Uji bagaimana perbaikan indikator kemiskinan, sanitasi, air minum, dan hunian layak memengaruhi "
        "probabilitas sebuah provinsi masuk Zona Merah Stunting (>=20%)."
    )

    preset_prov = st.selectbox(
        "Muat Nilai Awal dari Provinsi (opsional):",
        options=["-- Input Manual --"] + sorted(df_all["Provinsi"].tolist()),
    )
    if preset_prov != "-- Input Manual --":
        r_pre = df_all[df_all["Provinsi"] == preset_prov].iloc[0]
        v_miskin, v_san, v_air, v_hun = (
            float(r_pre["Penduduk_Miskin_Pct"]),
            float(r_pre["Sanitasi_Layak_Pct"]),
            float(r_pre["Air_Minum_Layak_Pct"]),
            float(r_pre["Hunian_Layak_Pct"]),
        )
    else:
        v_miskin, v_san, v_air, v_hun = 10.0, 85.0, 88.0, 65.0

    s1, s2, s3, s4 = st.columns(4)
    in_miskin = s1.slider("Penduduk Miskin (%)", 1.0, 35.0, v_miskin, 0.1)
    in_san = s2.slider("Sanitasi Layak (%)", 10.0, 100.0, v_san, 0.5)
    in_air = s3.slider("Air Minum Layak (%)", 20.0, 100.0, v_air, 0.5)
    in_hun = s4.slider("Hunian Layak (%)", 5.0, 100.0, v_hun, 0.5)

    X_live = pd.DataFrame(
        [
            {
                "Sanitasi_Layak_Pct": in_san,
                "Air_Minum_Layak_Pct": in_air,
                "Hunian_Layak_Pct": in_hun,
                "Penduduk_Miskin_Pct": in_miskin,
            }
        ]
    )
    prob_rf = float(rf_model.predict_proba(X_live)[0, 1]) * 100.0
    prob_xgb = float(xgb_model.predict_proba(X_live)[0, 1]) * 100.0
    prob_avg = (prob_rf + prob_xgb) / 2.0

    res_c1, res_c2, res_c3 = st.columns(3)
    res_c1.metric("Probabilitas Zona Merah (Random Forest)", f"{prob_rf:.1f}%")
    res_c2.metric("Probabilitas Zona Merah (XGBoost)", f"{prob_xgb:.1f}%")
    if prob_avg >= 60.0:
        res_c3.error(f"**PRIORITAS TINGGI (Zona Merah — {prob_avg:.1f}%)**\nRekomendasi: Paket Intensif Rp 2,58 Juta/balita + akselerasi WASH & pengentasan kemiskinan.")
    elif prob_avg >= 40.0:
        res_c3.warning(f"**PRIORITAS SEDANG (Zona Kuning — {prob_avg:.1f}%)**\nRekomendasi: PMT Pangan Lokal 56 hari (Rp 924.000/balita) & pengawasan berkala.")
    else:
        res_c3.success(f"**RISIKO RENDAH (Zona Hijau — {prob_avg:.1f}%)**\nRekomendasi: Pemantauan rutin & PMT edukatif 28 hari (Rp 462.000/balita).")

# ==============================================================================
# TAB 4: PRESKRIPTIF & CROSSCHECK APBN RI
# ==============================================================================
with tab4:
    st.subheader("Simulasi Optimasi Anggaran & Crosscheck Pagu DAK Nonfisik APBN RI")

    st.markdown("**Kalibrasi Parameter Biaya Satuan (Default Resmi: Juknis PMT Lokal Kemenkes 2025 — Rp 16.500/hari)**")
    b1, b2, b3, b4 = st.columns(4)
    in_b_hijau = b1.number_input("Zona Hijau (Rp/balita — 28 hr)", min_value=100_000, max_value=2_000_000, value=462_000, step=50_000)
    in_b_kuning = b2.number_input("Zona Kuning (Rp/balita — 56 hr)", min_value=200_000, max_value=3_000_000, value=924_000, step=50_000)
    in_b_merah = b3.number_input("Zona Merah (Rp/balita — Intensif)", min_value=500_000, max_value=6_000_000, value=2_580_000, step=100_000)
    in_pagu = b4.number_input("Pagu DAK Nonfisik APBN (Triliun Rp)", min_value=1.0, max_value=30.0, value=8.97, step=0.1)

    df_apbn_live, tot_tanpa_T, tot_bi_T, hemat_T, hemat_pct = calc_apbn(df_36, in_b_hijau, in_b_kuning, in_b_merah)
    sisa_pagu_T = in_pagu - tot_bi_T

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tanpa BI (Merata Intensif)", f"Rp {tot_tanpa_T:.2f} T", f"{tot_tanpa_T / in_pagu * 100:.1f}% dari Pagu")
    m2.metric("Dengan BI (Stratified Wilayah)", f"Rp {tot_bi_T:.2f} T", f"{tot_bi_T / in_pagu * 100:.1f}% dari Pagu")
    m3.metric("Penghematan Anggaran", f"Rp {hemat_T:.2f} T", f"-{hemat_pct:.1f}% biaya", delta_color="inverse")
    m4.metric(
        "Ruang Fiskal Sisa Pagu",
        f"Rp {sisa_pagu_T:.2f} T",
        "Masuk Pagu APBN" if sisa_pagu_T >= 0 else "Melebihi Pagu (Defisit)",
        delta_color="normal" if sisa_pagu_T >= 0 else "inverse",
    )

    g1, g2 = st.columns(2)
    with g1:
        fig_apbn = go.Figure(
            data=[
                go.Bar(
                    x=["Tanpa BI\n(Merata Intensif)", "Dengan BI\n(Stratified Wilayah)", "Pagu DAK Nonfisik\nStunting (Kemenkeu)"],
                    y=[tot_tanpa_T, tot_bi_T, in_pagu],
                    marker_color=["#94A3B8", "#0F766E", "#D97706"],
                    text=[f"Rp {tot_tanpa_T:.2f} T", f"Rp {tot_bi_T:.2f} T", f"Rp {in_pagu:.2f} T"],
                    textposition="outside",
                    width=0.52,
                )
            ]
        )
        fig_apbn.update_layout(
            title=f"Crosscheck Efisiensi Anggaran BI vs Pagu DAK Nonfisik APBN (Hemat {hemat_pct:.1f}%)",
            yaxis_title="Anggaran (Triliun Rupiah)",
            yaxis=dict(range=[0, max(tot_tanpa_T, tot_bi_T, in_pagu) * 1.22]),
            height=420,
        )
        st.plotly_chart(fig_apbn, use_container_width=True)

    with g2:
        zona_sum = (
            df_apbn_live.groupby("Zona_Prioritas", as_index=False)
            .agg(
                Jumlah_Provinsi=("Provinsi", "count"),
                Total_Balita=("Jumlah_Balita_Stunting_2024", "sum"),
                Tanpa_BI_T=("Anggaran_Tanpa_BI_Miliar", lambda s: s.sum() / 1000.0),
                Dengan_BI_T=("Anggaran_Dengan_BI_Miliar", lambda s: s.sum() / 1000.0),
            )
        )
        fig_z = px.bar(
            zona_sum.melt(
                id_vars="Zona_Prioritas",
                value_vars=["Tanpa_BI_T", "Dengan_BI_T"],
                var_name="Skenario",
                value_name="Triliun_Rp",
            ),
            x="Zona_Prioritas",
            y="Triliun_Rp",
            color="Skenario",
            barmode="group",
            text_auto=".2f",
            color_discrete_map={"Tanpa_BI_T": "#94A3B8", "Dengan_BI_T": "#0F766E"},
            labels={"Triliun_Rp": "Anggaran (Triliun Rp)", "Zona_Prioritas": ""},
            title="Perbandingan Kebutuhan Anggaran per Zona Prioritas",
            height=420,
        )
        st.plotly_chart(fig_z, use_container_width=True)

    st.success(
        f"**Rekomendasi Alokasi Cadangan:** Dengan skema BI berjenjang, kebutuhan dana turun menjadi **Rp {tot_bi_T:.2f} T** "
        f"({tot_bi_T / in_pagu * 100:.1f}% dari pagu DAK Nonfisik Rp {in_pagu:.2f} T). Sisa ruang fiskal sebesar **Rp {max(0.0, sisa_pagu_T):.2f} T** "
        "dapat diprioritaskan untuk afirmasi intervensi gizi intensif di **Papua Tengah** dan **Papua Pegunungan** serta penguatan surveilans e-PPGBM "
        "di 11 provinsi yang mengalami kenaikan prevalensi pada 2024."
    )

    st.markdown("#### Tabel Rincian Simulasi Anggaran 36 Provinsi")
    cols_show = [
        "Provinsi",
        "Zona_Prioritas",
        "Prevalensi_Stunting_2024_Pct",
        "Jumlah_Balita_Stunting_2024",
        "Biaya_Satuan_BI_Rp",
        "Anggaran_Tanpa_BI_Miliar",
        "Anggaran_Dengan_BI_Miliar",
    ]
    st.dataframe(
        df_apbn_live[cols_show].sort_values("Anggaran_Dengan_BI_Miliar", ascending=False),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Unduh Hasil Simulasi APBN 36 Provinsi (CSV)",
        data=df_apbn_live.to_csv(index=False).encode("utf-8"),
        file_name="Hasil_Simulasi_APBN_38_Provinsi.csv",
        mime="text/csv",
    )
