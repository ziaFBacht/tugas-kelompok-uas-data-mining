import streamlit as st
import joblib
import re
import time

# --- 1. KONFIGURASI HALAMAN (Wajib di baris pertama) ---
st.set_page_config(
    page_title="Whoosh Sentiment AI",
    page_icon="🚄",
    layout="wide", # Menggunakan lebar penuh layar
    initial_sidebar_state="expanded"
)

# --- 2. CSS KUSTOM (Agar tampilan lebih cantik) ---
st.markdown("""
<style>
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        height: 3em;
        border-radius: 10px;
    }
    .reportview-container {
        background: #f0f2f6;
    }
    .big-font {
        font-size:20px !important;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# --- 3. LOAD ASSETS (Model & Vectorizer) ---
@st.cache_resource
def load_assets():
    try:
        # Pastikan nama file sesuai dengan yang ada di folder Anda
        model = joblib.load('whoosh_best_model.pkl') 
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        return model, vectorizer
    except FileNotFoundError:
        return None, None

model, vectorizer = load_assets()

# --- 4. FUNGSI CLEANING ---
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text) # Hapus URL
    text = re.sub(r'[^a-zA-Z\s]', '', text) # Hapus simbol
    return text

# --- 5. SIDEBAR (PANEL KIRI) ---
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/0/0d/Whoosh_logo.svg/1200px-Whoosh_logo.svg.png", width=150)
    st.title("About Project")
    st.info(
        """
        Aplikasi ini menggunakan **Machine Learning** untuk mendeteksi sentimen publik terhadap layanan Kereta Cepat Whoosh.
        
        **Model:** Logistic Regression / SVM
        **Akurasi:** +/- 90%
        **Developer:** Tim Data Science
        """
    )
    st.write("---")
    st.write("© 2024 KCIC Sentiment Project")

# --- 6. HALAMAN UTAMA ---
st.title("🚄 Analisis Sentimen Publik")
st.markdown("### Dashboard Monitoring Opini Pengguna")
st.write("Tempelkan ulasan, tweet, atau komentar media sosial di bawah ini untuk dianalisis.")

# Layout Input
col1, col2 = st.columns([2, 1]) # Kolom kiri lebih lebar

with col1:
    user_input = st.text_area("", height=150, placeholder="Contoh: Keretanya nyaman banget, tapi tiketnya lumayan mahal sih...")

with col2:
    st.write("#### Panduan:")
    st.caption("1. Masukkan teks ulasan.")
    st.caption("2. Klik tombol 'Analisa'.")
    st.caption("3. AI akan menentukan apakah itu Positif, Negatif, atau Netral.")
    
    # Tombol Eksekusi
    predict_btn = st.button("🔍 Analisa Sekarang")

# --- 7. LOGIKA PREDIKSI ---
if predict_btn:
    if user_input.strip() == "":
        st.warning("⚠️ Mohon isi teks ulasan terlebih dahulu!")
    elif model is None:
        st.error("❌ ERROR: File model (.pkl) tidak ditemukan. Cek folder proyek!")
    else:
        # Efek Loading biar keren
        with st.spinner('Sedang memproses algoritma...'):
            time.sleep(1) # Delay buatan (kosmetik)
            
            # Preprocessing
            cleaned_text = clean_text(user_input)
            text_vec = vectorizer.transform([cleaned_text])
            
            # Prediksi
            pred_label = model.predict(text_vec)[0]

        # --- 8. MENAMPILKAN HASIL ---
        st.write("---")
        st.subheader("Hasil Analisis AI:")
        
        # Container hasil
        result_col1, result_col2, result_col3 = st.columns([1, 2, 1])
        
        with result_col2:
            # Logika Mapping (0=Neg, 1=Neu, 2=Pos)
            if pred_label == 2:
                st.success("### SENTIMEN: POSITIF 😊")
                st.balloons() # Efek balon jika positif
                st.write(f"Opini ini mendukung layanan Whoosh.")
                
            elif pred_label == 0:
                st.error("### SENTIMEN: NEGATIF 😡")
                st.write(f"Opini ini berisi keluhan atau kritik.")
                
            else:
                st.info("### SENTIMEN: NETRAL 😐")
                st.write(f"Opini ini bersifat objektif atau pertanyaan.")

        # --- 9. DEBUGGER (OPSIONAL) ---
        with st.expander("Lihat Detail Teknis (Untuk Data Scientist)"):
            st.text(f"Input Asli: {user_input}")
            st.text(f"Setelah Cleaning: {cleaned_text}")
            st.text(f"Raw Prediction Label: {pred_label}")