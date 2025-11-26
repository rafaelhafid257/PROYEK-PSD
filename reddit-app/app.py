import streamlit as st
import pandas as pd
import numpy as np
import re
import joblib
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Library khusus model (pastikan terinstall)
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

# ------------------------------------------------------------------------
# 1. KONFIGURASI & LOAD ASSETS
# ------------------------------------------------------------------------
st.set_page_config(page_title="Multi-Model Violation Detector", page_icon="🛡️", layout="wide")

@st.cache_resource
# Tambahkan import os di bagian paling atas
import os 

# ... (kode lainnya) ...

@st.cache_resource
def load_assets():
    # 1. Dapatkan lokasi absolut folder tempat app.py berada
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 2. Gabungkan lokasi folder dengan nama file
    scaler_path = os.path.join(current_dir, 'scaler.pkl')
    
    # Load Scaler
    scaler = joblib.load(scaler_path)
    
    # Load 5 Model (Gunakan os.path.join juga untuk setiap model)
    models = {}
    try:
        models['CatBoost'] = joblib.load(os.path.join(current_dir, 'catboost_model.pkl'))
        models['LightGBM'] = joblib.load(os.path.join(current_dir, 'lgbm_model.pkl'))
        models['Logistic Regression'] = joblib.load(os.path.join(current_dir, 'LR_model.pkl'))
        models['SVM'] = joblib.load(os.path.join(current_dir, 'SVM_model.pkl'))
        
        try:
            models['XGBoost'] = joblib.load(os.path.join(current_dir, 'xgb_model.pkl'))
        except:
            pass 
            
    except Exception as e:
        st.error(f"Error loading model file: {e}")
        return None, None, None

    # Load SBERT
    sbert = SentenceTransformer('all-MiniLM-L6-v2')
    
    return models, scaler, sbert

# Load data saat aplikasi mulai
assets = load_assets()
if assets[0] is None:
    st.stop()
models, scaler, sbert = assets

# ------------------------------------------------------------------------
# 2. FUNGSI PREPROCESSING
# ------------------------------------------------------------------------
COMMERCIAL_KEYWORDS = ['buy','sell','discount','click','visit','sale','offer','deal','promo','limited','subscribe','follow','join']
LEGAL_KEYWORDS = ['sue','lawyer','attorney','legal','court','judge','illegal','crime','police','arrest','felony','rights','damages','advice','is it legal']

def clean_text(txt):
    if pd.isna(txt): return ""
    txt = str(txt).lower()
    txt = re.sub(r"http\S+|www\S+", " URL ", txt)
    txt = re.sub(r'\s+', ' ', txt).strip()
    return txt

def extract_advanced_features(text):
    text = "" if pd.isna(text) else str(text)
    words = text.split()
    text_lower = text.lower()

    return {
        'length': len(text),
        'word_count': len(words),
        'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
        'has_url': int("http" in text or "www" in text),
        'special_char_count': len(re.findall(r'[!@#$%^&*()?]', text)),
        'exclamation_count': text.count('!'),
        'question_count': text.count('?'),
        'upper_ratio': sum(c.isupper() for c in text) / len(text) if text else 0,
        'commercial_keyword_count': sum(1 for kw in COMMERCIAL_KEYWORDS if kw in text_lower),
        'legal_keyword_count': sum(1 for kw in LEGAL_KEYWORDS if kw in text_lower),
    }

# ------------------------------------------------------------------------
# 3. UI & LOGIKA UTAMA
# ------------------------------------------------------------------------
st.title("🛡️ Multi-Model Reddit Classifier")
st.markdown("Membandingkan prediksi dari **CatBoost, LightGBM, Logistic Regression, SVM, dan XGBoost**.")

with st.expander("ℹ️ Informasi Fitur"):
    st.write("Sistem menggunakan SBERT Embedding + 10 Fitur Manual (Panjang teks, kata kunci legal/komersial, dll).")

col_input1, col_input2 = st.columns(2)
with col_input1:
    input_text = st.text_area("Komentar:", height=150, placeholder="Masukkan teks komentar di sini...")
with col_input2:
    input_rule = st.text_area("Aturan Komunitas:", height=150, value="No illegal content, harassment, or hate speech.")

if st.button("🔍 Analisis Semua Model", type="primary"):
    if not input_text:
        st.warning("Mohon isi teks komentar.")
    else:
        with st.spinner('Mengekstrak fitur & Melakukan prediksi...'):
            
            # --- A. Feature Engineering ---
            text_clean = clean_text(input_text)
            rule_clean = clean_text(input_rule)
            
            manual_feats = extract_advanced_features(text_clean)
            
            # SBERT
            body_emb = sbert.encode([text_clean])
            rule_emb = sbert.encode([rule_clean])
            
            sim_score = cosine_similarity(body_emb, rule_emb)[0][0]
            diff = np.linalg.norm(body_emb[0] - rule_emb[0])
            body_mag = np.linalg.norm(body_emb[0])
            rule_mag = np.linalg.norm(rule_emb[0])

            feature_data = {
                **manual_feats,
                'sim_rule': sim_score,
                'emb_diff': diff,
                'body_mag': body_mag,
                'rule_mag': rule_mag
            }
            
            df_input = pd.DataFrame([feature_data])
            
            # Scaling (Penting: urutan kolom harus sama dengan saat training)
            try:
                df_input = df_input.reindex(columns=scaler.feature_names_in_, fill_value=0)
                X_scaled = scaler.transform(df_input)
            except Exception as e:
                st.error(f"Error pada Scaling data. Pastikan Scaler cocok dengan fitur. Detail: {e}")
                st.stop()

            # --- B. Prediksi Loop 5 Model ---
            results = []
            
            for name, model in models.items():
                try:
                    # Prediksi Probabilitas (Kelas 1 = Pelanggaran)
                    prob = model.predict_proba(X_scaled)[0][1]
                    status = "MELANGGAR" if prob > 0.5 else "AMAN"
                    color = "red" if prob > 0.5 else "green"
                    
                    results.append({
                        "Model": name,
                        "Probabilitas": f"{prob:.2%}",
                        "Status": status,
                        "Score_Raw": prob 
                    })
                except Exception as e:
                    results.append({"Model": name, "Probabilitas": "Error", "Status": str(e), "Score_Raw": 0})

            # --- C. Tampilan Hasil ---
            
            # Tampilkan Metrics Berjejer
            st.divider()
            st.subheader("📊 Hasil Prediksi")
            
            cols = st.columns(len(results))
            for i, res in enumerate(results):
                with cols[i]:
                    st.metric(
                        label=res["Model"], 
                        value=res["Probabilitas"], 
                        delta=res["Status"],
                        delta_color="inverse" if res["Status"]=="MELANGGAR" else "normal"
                    )

            # Tampilkan Dataframe detail
            st.write("")
            st.write("### Detail Komparasi")
            res_df = pd.DataFrame(results).drop(columns=["Score_Raw"])
            st.table(res_df)

            # Tampilkan Fitur yang diekstrak (untuk debugging/info)
            with st.expander("Lihat Nilai Fitur Ekstraksi"):

                st.json(feature_data)
