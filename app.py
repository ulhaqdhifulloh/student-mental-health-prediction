import streamlit as st
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")

# Load the trained model
@st.cache_resource
def load_model():
    try:
        model = joblib.load("best_classification_model_v2.joblib")
        return model
    except FileNotFoundError:
        st.error("❌ Error: File model tidak ditemukan. Pastikan file 'best_classification_model_v2.joblib' ada di repository.")
        st.info("📁 File yang dibutuhkan: best_classification_model_v2.joblib")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error saat memuat model: {str(e)}")
        st.info("🔧 Silakan hubungi developer untuk mengatasi masalah ini.")
        st.stop()

# Initialize scaler for CGPA normalization
@st.cache_resource
def init_scaler():
    dummy_data = pd.DataFrame({'cgpa': [0.995, 4.0]})
    scaler = StandardScaler()
    scaler.fit(dummy_data[['cgpa']])
    return scaler

# Initialize model and scaler with error handling
try:
    model = load_model()
    scaler = init_scaler()
    st.success("✅ Model berhasil dimuat!")
except Exception as e:
    st.error(f"❌ Gagal menginisialisasi aplikasi: {str(e)}")
    st.stop()

# Model features
expected_features = ['gender', 'cgpa', 'marital_status', 'anxiety', 'panic_attack', 'course_Other']

def preprocess_input(gender, course, year_of_study, cgpa_input, marital_status, anxiety, panic_attack):
    """Preprocess input data to match model's expected format"""
    input_data = {
        'gender': 1 if gender == "Perempuan" else 0,
        'cgpa': cgpa_input,
        'marital_status': 1 if marital_status == "Menikah" else 0,
        'anxiety': 1 if anxiety == "Ya" else 0,
        'panic_attack': 1 if panic_attack == "Ya" else 0,
        'course_Other': 1 if course == "Other" else 0,
    }
    
    input_df = pd.DataFrame([input_data])
    final_input_df = input_df[expected_features]
    
    # Scale CGPA feature
    final_input_df['cgpa'] = scaler.transform(final_input_df[['cgpa']])
    
    return final_input_df

# Page configuration
st.set_page_config(
    page_title="Deteksi Risiko Depresi Mahasiswa",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Deteksi Risiko Depresi Mahasiswa")

# Debug info (remove in production)
if st.checkbox("🔧 Show Debug Info"):
    import os
    st.write("📁 Current working directory:", os.getcwd())
    st.write("📄 Files in directory:", os.listdir("."))
    st.write("🤖 Model type:", type(model).__name__)
    st.write("📊 Expected features:", expected_features)

st.markdown("---")

# Create horizontal layout using columns
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📝 Input Data Mahasiswa")
    
    # Create sub-columns for better organization
    input_col1, input_col2 = st.columns(2)
    
    with input_col1:
        gender = st.selectbox("👤 Jenis Kelamin", ["Laki-laki", "Perempuan"])
        course = st.selectbox("📚 Program Studi", [
            "IT/Computing", "Engineering", "Islamic Studies", "Science", 
            "Business", "Psychology", "Social Sciences", "Law", 
            "Nursing", "Education", "Other"
        ])
        cgpa_input = st.number_input("📊 CGPA", min_value=0.0, max_value=4.0, value=3.0, step=0.01)
        anxiety = st.selectbox("😰 Mengalami Kecemasan?", ["Tidak", "Ya"])
    
    with input_col2:
        age = st.slider("🎂 Usia", 18, 30, 20)
        year_of_study = st.selectbox("📅 Tahun Studi", ["Tahun 1", "Tahun 2", "Tahun 3", "Tahun 4"])
        marital_status = st.selectbox("💍 Status Pernikahan", ["Belum Menikah", "Menikah"])
        panic_attack = st.selectbox("😨 Mengalami Panic Attack?", ["Tidak", "Ya"])

with col2:
    st.subheader("🎯 Hasil Prediksi")
    
    if st.button("🔍 Prediksi Risiko Depresi", type="primary", use_container_width=True):
        try:
            # Process input and make prediction
            input_df_processed = preprocess_input(gender, course, year_of_study, cgpa_input, marital_status, anxiety, panic_attack)
            
            prediction = model.predict(input_df_processed)
            prediction_proba = model.predict_proba(input_df_processed)[:, 1]
            
            # Display results with better formatting
            if prediction[0] == 1:
                st.error("⚠️ **Berisiko Mengalami Depresi**")
                st.metric("Probabilitas Depresi", f"{prediction_proba[0]:.1%}")
            else:
                st.success("✅ **Tidak Berisiko Mengalami Depresi**")
                st.metric("Probabilitas Depresi", f"{prediction_proba[0]:.1%}")
            
            # Progress bar for visual representation
            st.progress(prediction_proba[0])
            
            st.info("💡 **Catatan:** Ini adalah prediksi berdasarkan model machine learning dan bukan diagnosis medis resmi.")
            
        except Exception as e:
            st.error(f"❌ Error saat melakukan prediksi: {str(e)}")
            st.info("🔧 Silakan coba lagi atau hubungi developer.")
    
    # Add information box
    with st.expander("ℹ️ Informasi Model"):
        st.write("""
        **Model yang digunakan:**
        - Algoritma: Classification Model v2
        - Fitur utama: Gender, CGPA, Status Pernikahan, Kecemasan, Panic Attack, Program Studi
        - Akurasi model telah divalidasi menggunakan data testing
        """)

st.markdown("---")
st.markdown("*Dikembangkan oleh: Dhifulloh Dhiya Ulhaq | Pelatihan Associate Data Scientist 2025*")