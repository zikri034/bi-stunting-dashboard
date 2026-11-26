import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

st.set_page_config(
    page_title="Dashboard BI Stunting Balita — Improving Health Care & Reducing Costs",
    page_icon="🩺",
    layout="wide",
)

# ------------------------------------------------------------------------------
# HELPER: LOAD DATASET & MODEL (TAHAN PERBEDAAN VERSI PYTHON / XGBOOST)
# ------------------------------------------------------------------------------
MODEL_JSON_PATH = "model_artifacts/model_xgb_stunting.json"
MODEL_JOBLIB_PATH = "model_artifacts/model_xgb_stunting.joblib"
META_PATH = "model_artifacts/model_metadata.json"
DATA_CANDIDATES = [
    "stunting_dashboard_data.csv",
    "stunting_cleaned.csv",
    "stunting_cleaned.csv.xlsx",
    "stunting_cleaned.xlsx",
]


@st.cache_data
def load_raw_dataset():
    data_path = next((p for p in DATA_CANDIDATES if os.path.exists(p)), None)
    if data_path is None:
        return None, None
    if data_path.endswith((".xlsx", ".xls")):
        df = pd.read_excel(data_path)
    else:
        df = pd.read_csv(data_path)

    if "is_stunted" not in df.columns and "Malnutrition_Status" in df.columns:
        df["is_stunted"] = (df["Malnutrition_Status"].astype(str).str.lower() == "stunted").astype(int)
    if "Stunting_Label" not in df.columns and "is_stunted" in df.columns:
        df["Stunting_Label"] = df["is_stunted"].map({1: "Stunted", 0: "Non-Stunted"})
    return df, data_path


@st.cache_resource
def load_or_train_model(df_for_fallback):
    # 1. Coba muat metadata terlebih dahulu jika ada
    meta = None
    if os.path.exists(META_PATH):
        with open(META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)

    # 2. Prioritas 1: muat format native XGBoost JSON (aman lintas versi Python/XGBoost)
    if os.path.exists(MODEL_JSON_PATH) and meta is not None:
        try:
            m = XGBClassifier()
            m.load_model(MODEL_JSON_PATH)
            return m, meta
        except Exception:
            pass

    # 3. Prioritas 2: muat joblib jika versi XGBoost cocok
    if os.path.exists(MODEL_JOBLIB_PATH) and meta is not None:
        try:
            m = joblib.load(MODEL_JOBLIB_PATH)
            return m, meta
        except Exception:
            pass

    # 4. Fallback otomatis (~1-2 detik): latih ulang model XGBoost Skenario B persis sama & simpan ke JSON
    if df_for_fallback is None:
        return None, None

    cat_base = [c for c in ["Exclusive_Breastfeeding", "Recent_Diarrhea", "Sanitation_Facility", "Wealth_Index"] if c in df_for_fallback.columns]
    num_cols = [c for c in [
        "Current_Weight_kg", "Height_cm", "MUAC_cm",
        "Weight_for_Age_Z", "Height_for_Age_Z", "Weight_for_Height_Z",
        "Child_Age_Months", "Birth_Weight_kg", "Mother_Age", "Mother_BMI",
        "ANC_Visits", "Breastfeeding_Duration", "Dietary_Diversity_Score",
        "Meal_Frequency", "Distance_to_Health_Center_km", "Household_Monthly_Income",
    ] if c in df_for_fallback.columns]

    df_enc = df_for_fallback.copy()
    label_mappings = {}
    encoded_cats = []
    for col in cat_base:
        le = LabelEncoder()
        enc_col = f"{col}_encoded"
        df_enc[enc_col] = le.fit_transform(df_enc[col].astype(str))
        label_mappings[col] = {cls: int(idx) for idx, cls in enumerate(le.classes_)}
        encoded_cats.append(enc_col)

    feat_cols = num_cols + encoded_cats
    X = df_enc[feat_cols]
    y = df_enc["is_stunted"]
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)

    m = XGBClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=5,
        scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=-1
    )
    m.fit(X_tr, y_tr)

    meta = {
        "feature_cols": feat_cols,
        "numeric_cols": num_cols,
        "categorical_cols": cat_base,
        "label_mappings": label_mappings,
        "thresholds": {"low_max": 0.30, "high_min": 0.70},
    }
    try:
        os.makedirs("model_artifacts", exist_ok=True)
        m.save_model(MODEL_JSON_PATH)
        with open(META_PATH, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    except Exception:
        pass
    return m, meta


@st.cache_data
def enrich_with_risk(df, _model, _meta):
    df = df.copy()
    if "risk_prob" not in df.columns and _model is not None and _meta is not None:
        df_tmp = df.copy()
        for col, mapping in _meta["label_mappings"].items():
            if col in df_tmp.columns:
                df_tmp[f"{col}_encoded"] = df_tmp[col].astype(str).map(mapping).fillna(0).astype(int)
        feat_cols = _meta["feature_cols"]
        if all(c in df_tmp.columns for c in feat_cols):
            df["risk_prob"] = _model.predict_proba(df_tmp[feat_cols])[:, 1]

    if "risk_category" not in df.columns and "risk_prob" in df.columns:
        df["risk_category"] = np.where(
            df["risk_prob"] < 0.30,
            "Risiko Rendah",
            np.where(df["risk_prob"] <= 0.70, "Risiko Sedang", "Risiko Tinggi"),
        )
    return df


df_raw, loaded_file = load_raw_dataset()
model, meta = load_or_train_model(df_raw)
df_all = enrich_with_risk(df_raw, model, meta) if df_raw is not None else None

st.title("Dashboard Business Intelligence: Determinan, Prediksi & Optimasi Intervensi Stunting Balita")
st.caption(
    "Empat Pilar BI (Deskriptif · Diagnostik · Prediktif · Preskriptif) — "
    "Mendukung Improving Health Care & Reducing Costs pada Layanan Posyandu dan Puskesmas"
)

if df_all is None or model is None:
    st.warning(
        "File dataset belum ditemukan di folder aplikasi ini. Pastikan file `stunting_cleaned.csv` "
        "(atau `stunting_cleaned.csv.xlsx` / `stunting_dashboard_data.csv`) berada satu folder "
        "dengan `dashboard_bi_stunting.py`."
    )
    st.stop()

# ------------------------------------------------------------------------------
# SIDEBAR FILTER INTERAKTIF
# ------------------------------------------------------------------------------
st.sidebar.header("Filter Data Populasi")
st.sidebar.caption(f"Sumber aktif: `{loaded_file}` ({len(df_all):,} baris)")

df_f = df_all.copy()
if "Region" in df_f.columns:
    regions = sorted(df_f["Region"].dropna().unique().tolist())
    sel_regions = st.sidebar.multiselect("Wilayah (Region)", regions, default=regions)
    if sel_regions:
        df_f = df_f[df_f["Region"].isin(sel_regions)]

if "Residence_Type" in df_f.columns:
    res_opts = sorted(df_f["Residence_Type"].dropna().unique().tolist())
    sel_res = st.sidebar.multiselect("Tipe Tempat Tinggal", res_opts, default=res_opts)
    if sel_res:
        df_f = df_f[df_f["Residence_Type"].isin(sel_res)]

if "Wealth_Index" in df_f.columns:
    w_opts = sorted(df_f["Wealth_Index"].dropna().unique().tolist())
    sel_w = st.sidebar.multiselect("Indeks Kesejahteraan (Wealth Index)", w_opts, default=w_opts)
    if sel_w:
        df_f = df_f[df_f["Wealth_Index"].isin(sel_w)]

if "risk_category" in df_f.columns:
    r_opts = ["Risiko Rendah", "Risiko Sedang", "Risiko Tinggi"]
    sel_r = st.sidebar.multiselect("Kategori Risiko BI", r_opts, default=r_opts)
    if sel_r:
        df_f = df_f[df_f["risk_category"].isin(sel_r)]

if len(df_f) == 0:
    st.error("Tidak ada data yang cocok dengan kombinasi filter. Silakan perluas filter di sidebar.")
    st.stop()

# ------------------------------------------------------------------------------
# 4 KARTU KPI EKSEKUTIF
# ------------------------------------------------------------------------------
n_total = len(df_f)
n_stunted = int(df_f["is_stunted"].sum())
prev_pct = (n_stunted / n_total) * 100
n_high = int((df_f["risk_category"] == "Risiko Tinggi").sum()) if "risk_category" in df_f.columns else 0
high_pct = (n_high / n_total) * 100

cost_map_default = {"Risiko Rendah": 0.5, "Risiko Sedang": 2.0, "Risiko Tinggi": 3.5}
blanket_m = (n_total * 3.5) / 1000.0
bi_m = (df_f["risk_category"].map(cost_map_default).sum()) / 1000.0 if "risk_category" in df_f.columns else blanket_m
save_m = blanket_m - bi_m
save_pct = (save_m / blanket_m * 100) if blanket_m > 0 else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Balita Dianalisis", f"{n_total:,}")
k2.metric("Prevalensi Stunting", f"{prev_pct:.2f}%", f"{n_stunted:,} balita")
k3.metric("Prioritas Risiko Tinggi", f"{n_high:,}", f"{high_pct:.1f}% populasi")
k4.metric("Penghematan Anggaran (BI)", f"Rp {save_m:.2f} M", f"-{save_pct:.1f}% biaya")

st.divider()

# ------------------------------------------------------------------------------
# 4 TAB UTAMA SESUAI 4 PILAR BUSINESS INTELLIGENCE
# ------------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Deskriptif (Profil Populasi)",
    "2. Diagnostik (Determinan)",
    "3. Prediktif & Skrining Live",
    "4. Preskriptif & Reducing Costs",
])

# ============================= TAB 1: DESKRIPTIF ==============================
with tab1:
    st.subheader("Profil Demografi, Status Gizi & Sebaran Antropometri")
    c1, c2 = st.columns(2)
    with c1:
        if "Malnutrition_Status" in df_f.columns:
            ms_vc = df_f["Malnutrition_Status"].value_counts().reset_index()
            ms_vc.columns = ["Status Gizi", "Jumlah"]
            fig1 = px.bar(
                ms_vc, x="Status Gizi", y="Jumlah", color="Status Gizi", text="Jumlah",
                color_discrete_map={"Normal": "#0F766E", "Underweight": "#2563EB", "Stunted": "#DC2626", "Wasted": "#D97706"},
                title="Distribusi Status Gizi Balita (Malnutrition Status)"
            )
            fig1.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig1.update_layout(showlegend=False)
            st.plotly_chart(fig1, use_container_width=True)

    with c2:
        if "Height_for_Age_Z" in df_f.columns:
            fig2 = px.histogram(
                df_f, x="Height_for_Age_Z", nbins=35, color_discrete_sequence=["#0F766E"],
                title="Distribusi Height-for-Age Z-Score (TB/U) vs Ambang WHO/Permenkes"
            )
            fig2.add_vline(x=-2.0, line_dash="dash", line_color="#DC2626", annotation_text="Batas Stunting (-2 SD)")
            fig2.add_vline(x=-3.0, line_dash="dot", line_color="#991B1B", annotation_text="Severely Stunted (-3 SD)")
            st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        if "Child_Age_Months" in df_f.columns:
            fig3 = px.histogram(
                df_f, x="Child_Age_Months", nbins=30, color="Stunting_Label",
                color_discrete_map={"Stunted": "#DC2626", "Non-Stunted": "#0F766E"},
                barmode="overlay", opacity=0.7, title="Sebaran Usia Balita (Bulan) Berdasarkan Status Stunting"
            )
            st.plotly_chart(fig3, use_container_width=True)
    with c4:
        if "Wealth_Index" in df_f.columns:
            fig4 = px.pie(df_f, names="Wealth_Index", hole=0.4, title="Proporsi Indeks Kesejahteraan Rumah Tangga")
            st.plotly_chart(fig4, use_container_width=True)

# ============================= TAB 2: DIAGNOSTIK ==============================
with tab2:
    st.subheader("Perbandingan Indikator Klinis & Faktor Risiko Lingkungan")
    d1, d2 = st.columns(2)
    with d1:
        num_choice = st.selectbox(
            "Pilih Variabel Numerik untuk Dibandingkan (Stunted vs Non-Stunted):",
            [c for c in ["Height_for_Age_Z", "Weight_for_Age_Z", "Weight_for_Height_Z", "Birth_Weight_kg", "MUAC_cm", "Dietary_Diversity_Score", "Household_Monthly_Income"] if c in df_f.columns]
        )
        fig_box = px.box(
            df_f, x="Stunting_Label", y=num_choice, color="Stunting_Label",
            color_discrete_map={"Stunted": "#DC2626", "Non-Stunted": "#16A34A"},
            title=f"Perbandingan {num_choice} Berdasarkan Status Stunting"
        )
        fig_box.update_traces(boxmean=True)
        fig_box.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(fig_box, use_container_width=True)

    with d2:
        cat_choice = st.selectbox(
            "Pilih Faktor Kategorikal untuk Melihat Prevalensi Stunting (%):",
            [c for c in ["Wealth_Index", "Food_Security_Status", "Residence_Type", "Sanitation_Facility", "Drinking_Water_Source", "Recent_Diarrhea", "Exclusive_Breastfeeding", "Mother_Education"] if c in df_f.columns]
        )
        prev_cat = df_f.groupby(cat_choice)["is_stunted"].mean().mul(100).reset_index()
        prev_cat.columns = [cat_choice, "Prevalensi Stunting (%)"]
        fig_cat = px.bar(
            prev_cat, x=cat_choice, y="Prevalensi Stunting (%)", text="Prevalensi Stunting (%)",
            color_discrete_sequence=["#0F5257"],
            title=f"Prevalensi Stunting (%) Menurut {cat_choice}"
        )
        fig_cat.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        st.plotly_chart(fig_cat, use_container_width=True)

# ===================== TAB 3: PREDIKTIF & SKRINING LIVE =======================
with tab3:
    st.subheader("Performa Model Klasifikasi (Skenario A vs B) & Simulasi Skrining Balita")

    perf_csv = "output_tabel/Tabel_4_8_Perbandingan_Skenario_A_vs_B.csv"
    if os.path.exists(perf_csv):
        df_perf = pd.read_csv(perf_csv)
    else:
        df_perf = pd.DataFrame([
            {"Skenario": "Skenario A (Non-Z-Score)", "Model": "XGBoost", "Accuracy": 0.5753, "Precision": 0.2316, "Recall": 0.3548, "F1-Score": 0.2802, "ROC-AUC": 0.5061},
            {"Skenario": "Skenario B (Skrining Klinis)", "Model": "Logistic Regression", "Accuracy": 0.7057, "Precision": 0.4289, "Recall": 0.7940, "F1-Score": 0.5569, "ROC-AUC": 0.7321},
            {"Skenario": "Skenario B (Skrining Klinis)", "Model": "Random Forest", "Accuracy": 0.7507, "Precision": 0.4795, "Recall": 0.8183, "F1-Score": 0.6047, "ROC-AUC": 0.8404},
            {"Skenario": "Skenario B (Skrining Klinis)", "Model": "XGBoost (Terpilih)", "Accuracy": 0.7747, "Precision": 0.5094, "Recall": 0.8941, "F1-Score": 0.6490, "ROC-AUC": 0.8769},
        ])
    with st.expander("Lihat Ringkasan Evaluasi Model (5-Fold CV ROC-AUC XGBoost Skenario B = 0,8687 ± 0,0067)", expanded=False):
        st.dataframe(df_perf, use_container_width=True, hide_index=True)

    st.markdown("### Form Skrining Dini Balita (Posyandu / Puskesmas)")
    feature_cols = meta["feature_cols"]
    label_mappings = meta["label_mappings"]

    with st.form("form_skrining"):
        fc1, fc2 = st.columns(2)
        with fc1:
            st.markdown("**A. Antropometri & Klinis**")
            child_age = st.slider("Usia Balita (Bulan)", 1, 59, 24)
            birth_weight = st.number_input("Berat Lahir (kg)", 1.0, 5.5, 2.8, step=0.1)
            curr_weight = st.number_input("Berat Saat Ini (kg)", 2.0, 25.0, 9.8, step=0.1)
            height_cm = st.number_input("Tinggi / Panjang Badan (cm)", 40.0, 120.0, 79.0, step=0.5)
            muac_cm = st.number_input("LILA / MUAC (cm)", 8.0, 20.0, 12.8, step=0.1)
            haz = st.number_input("Z-Score TB/U (Height-for-Age)", -6.0, 4.0, -2.4, step=0.1)
            waz = st.number_input("Z-Score BB/U (Weight-for-Age)", -6.0, 4.0, -1.8, step=0.1)
            whz = st.number_input("Z-Score BB/TB (Weight-for-Height)", -6.0, 4.0, -0.8, step=0.1)
        with fc2:
            st.markdown("**B. Pola Asuh, Ibu, Sanitasi & Ekonomi**")
            mother_age = st.slider("Usia Ibu (Tahun)", 15, 50, 27)
            mother_bmi = st.number_input("BMI Ibu (kg/m²)", 14.0, 40.0, 20.5, step=0.1)
            anc_visits = st.slider("Kunjungan ANC Saat Hamil", 0, 10, 4)
            bf_duration = st.slider("Durasi Menyusui (Bulan)", 0, 24, 12)
            dds = st.slider("Skor Keragaman Pangan (1–8)", 1, 8, 3)
            meal_freq = st.slider("Frekuensi Makan / Hari", 1, 5, 3)
            dist_km = st.number_input("Jarak ke Puskesmas (km)", 0.1, 50.0, 10.0, step=0.5)
            income = st.number_input("Pendapatan Bulanan Keluarga", 500.0, 25000.0, 4500.0, step=250.0)
            excl_bf = st.selectbox("ASI Eksklusif", list(label_mappings["Exclusive_Breastfeeding"].keys()))
            diarrhea = st.selectbox("Riwayat Diare Baru-baru Ini", list(label_mappings["Recent_Diarrhea"].keys()))
            sanitation = st.selectbox("Fasilitas Sanitasi", list(label_mappings["Sanitation_Facility"].keys()))
            wealth = st.selectbox("Indeks Kesejahteraan (Wealth Index)", list(label_mappings["Wealth_Index"].keys()))

        submitted = st.form_submit_button("Analisis Risiko & Rekomendasi Intervensi", type="primary")

    if submitted:
        inp = {
            "Current_Weight_kg": curr_weight, "Height_cm": height_cm, "MUAC_cm": muac_cm,
            "Weight_for_Age_Z": waz, "Height_for_Age_Z": haz, "Weight_for_Height_Z": whz,
            "Child_Age_Months": child_age, "Birth_Weight_kg": birth_weight,
            "Mother_Age": mother_age, "Mother_BMI": mother_bmi, "ANC_Visits": anc_visits,
            "Breastfeeding_Duration": bf_duration, "Dietary_Diversity_Score": dds,
            "Meal_Frequency": meal_freq, "Distance_to_Health_Center_km": dist_km,
            "Household_Monthly_Income": income,
            "Exclusive_Breastfeeding_encoded": label_mappings["Exclusive_Breastfeeding"][excl_bf],
            "Recent_Diarrhea_encoded": label_mappings["Recent_Diarrhea"][diarrhea],
            "Sanitation_Facility_encoded": label_mappings["Sanitation_Facility"][sanitation],
            "Wealth_Index_encoded": label_mappings["Wealth_Index"][wealth],
        }
        X_new = pd.DataFrame([[inp[c] for c in feature_cols]], columns=feature_cols)
        prob = float(model.predict_proba(X_new)[0, 1])

        override_note = ""
        if prob >= 0.70 or haz < -3.0:
            tier = "RISIKO TINGGI (Prioritas Medis)"
            paket = "Paket Medis & Gizi Intensif (Rp 3,5 Jt/thn)"
            if prob < 0.70 and haz < -3.0:
                override_note = "Status dinaikkan otomatis oleh Clinical Safety Override (TB/U < −3,0 SD / Severely Stunted sesuai Permenkes No. 2/2020)."
        elif prob >= 0.30:
            tier = "RISIKO SEDANG (Pengawasan)"
            paket = "Paket PMT Lokal & WASH (Rp 2,0 Jt/thn)"
        else:
            tier = "RISIKO RENDAH (Pemeliharaan)"
            paket = "Paket Edukasi & Posyandu (Rp 0,5 Jt/thn)"

        r1, r2, r3 = st.columns(3)
        r1.metric("Skor Probabilitas XGBoost", f"{prob * 100:.1f}%")
        if "TINGGI" in tier:
            r2.error(tier)
        elif "SEDANG" in tier:
            r2.warning(tier)
        else:
            r2.success(tier)
        r3.info(paket)

        if override_note:
            st.warning(override_note)

        st.markdown("**Rekomendasi Aksi Operasional (Posyandu / Puskesmas):**")
        if "TINGGI" in tier:
            st.write("- Rujuk segera ke Puskesmas / Dokter Spesialis Anak untuk evaluasi klinis, tata laksana gizi intensif, dan pemantauan pertumbuhan mingguan.")
        elif "SEDANG" in tier:
            st.write("- Berikan Pemberian Makanan Tambahan (PMT) berbasis protein hewani lokal, konseling MP-ASI, dan pantau tren tinggi badan bulanan.")
        else:
            st.write("- Pertahankan pola makan bergizi seimbang dan lakukan penimbangan serta pengukuran tinggi badan rutin setiap bulan di Posyandu.")
        if haz < -2.0:
            st.write(f"- Nilai Z-score TB/U ({haz:.1f} SD) di bawah batas −2,0 SD: wajib verifikasi pengukuran tinggi/panjang badan.")
        if birth_weight < 2.5:
            st.write("- Riwayat BBLR (< 2,5 kg): lakukan pemantauan catch-up growth berkala.")
        if dds < 4:
            st.write("- Keragaman pangan rendah: tambahkan minimal 1 porsi protein hewani harian (telur, ikan, ayam).")
        if str(diarrhea).lower() == "yes" or str(sanitation).lower() == "unimproved":
            st.write("- Faktor infeksi/sanitasi terdeteksi: lakukan edukasi PHBS, pemberian zinc/oralit bila diare, dan perbaikan sanitasi (WASH).")

# ================== TAB 4: PRESKRIPTIF & REDUCING COSTS =======================
with tab4:
    st.subheader("Stratifikasi Risiko, Simulasi Penghematan Biaya (Reducing Costs) & ROI")

    st.markdown("**Pengaturan Asumsi Biaya Intervensi (What-If Simulator — Rp Juta / Balita / Tahun):**")
    s1, s2, s3, s4 = st.columns(4)
    c_low = s1.number_input("Paket Risiko Rendah (Rp Jt)", 0.1, 5.0, 0.5, step=0.1)
    c_med = s2.number_input("Paket Risiko Sedang (Rp Jt)", 0.5, 10.0, 2.0, step=0.25)
    c_high = s3.number_input("Paket Risiko Tinggi (Rp Jt)", 1.0, 15.0, 3.5, step=0.25)
    c_loss = s4.number_input("Beban Dampak Stunting (Rp Jt)", 5.0, 50.0, 15.0, step=1.0)

    unit_c = {"Risiko Rendah": c_low, "Risiko Sedang": c_med, "Risiko Tinggi": c_high}
    seg_order = ["Risiko Rendah", "Risiko Sedang", "Risiko Tinggi"]
    sim_rows = []
    for cat in seg_order:
        sub = df_f[df_f["risk_category"] == cat]
        n_c = len(sub)
        p_avg = float(sub["risk_prob"].mean()) if n_c > 0 else 0.0
        exp_loss = p_avg * c_loss
        roi = ((exp_loss - unit_c[cat]) / unit_c[cat] * 100) if unit_c[cat] > 0 else 0.0
        sim_rows.append({
            "Kategori Risiko": cat,
            "Jumlah Balita": n_c,
            "Prob. Rata-rata": round(p_avg, 3),
            "Biaya Pencegahan (Rp Jt)": unit_c[cat],
            "Estimasi Beban Dampak (Rp Jt)": round(exp_loss, 2),
            "ROI (%)": round(roi, 1),
            "Total Anggaran (Rp Miliar)": round((n_c * unit_c[cat]) / 1000.0, 2),
        })
    sim_df = pd.DataFrame(sim_rows)
    tot_blanket = (len(df_f) * c_high) / 1000.0
    tot_bi = sim_df["Total Anggaran (Rp Miliar)"].sum()
    hemat_rp = tot_blanket - tot_bi
    hemat_pct = (hemat_rp / tot_blanket * 100) if tot_blanket > 0 else 0.0

    p1, p2 = st.columns(2)
    with p1:
        fig_pie = px.pie(
            sim_df, names="Kategori Risiko", values="Jumlah Balita",
            color="Kategori Risiko",
            color_discrete_map={"Risiko Rendah": "#16A34A", "Risiko Sedang": "#F59E0B", "Risiko Tinggi": "#DC2626"},
            hole=0.35, title="Distribusi Stratifikasi Risiko Balita"
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with p2:
        fig_sav = go.Figure(data=[
            go.Bar(
                x=["Tanpa BI (Intervensi Merata)", "Dengan BI (Stratified Targeting)"],
                y=[tot_blanket, tot_bi],
                marker_color=["#94A3B8", "#0F766E"],
                text=[f"Rp {tot_blanket:.2f} M", f"Rp {tot_bi:.2f} M"],
                textposition="outside",
            )
        ])
        fig_sav.update_layout(
            title=f"Perbandingan Total Anggaran: Hemat Rp {hemat_rp:.2f} Miliar ({hemat_pct:.1f}%)",
            yaxis_title="Total Anggaran (Miliar Rupiah)",
            yaxis_range=[0, tot_blanket * 1.2],
        )
        st.plotly_chart(fig_sav, use_container_width=True)

    fig_roi = px.bar(
        sim_df, x="Kategori Risiko", y="ROI (%)", color="Kategori Risiko", text="ROI (%)",
        color_discrete_map={"Risiko Rendah": "#16A34A", "Risiko Sedang": "#F59E0B", "Risiko Tinggi": "#DC2626"},
        title="Return on Investment (ROI) Pencegahan Stunting per Segmen Risiko"
    )
    fig_roi.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_roi.update_layout(showlegend=False)
    st.plotly_chart(fig_roi, use_container_width=True)

    st.dataframe(sim_df, use_container_width=True, hide_index=True)
