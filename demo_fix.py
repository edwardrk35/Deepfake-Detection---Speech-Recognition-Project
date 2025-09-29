import streamlit as st
import librosa
import numpy as np
import joblib
import os
import librosa.display
import tensorflow as tf
from tensorflow.keras.models import load_model
import tempfile
import matplotlib.pyplot as plt

# Set halaman
st.set_page_config(
    page_title="Deteksi Audio Palsu",
    page_icon="🎵",
    layout="wide"
)

# Judul aplikasi
st.title("🎵 Aplikasi Deteksi Audio Palsu")
st.markdown("Upload file audio (.wav) untuk mendeteksi apakah audio tersebut asli atau palsu.")

# Path tempat model tersimpan
MODELS_FOLDER = "models"

# Function untuk ekstraksi fitur audio (sama seperti dalam training)
def extract_features(file_path, augment=False):
    # Load audio file
    y, sr = librosa.load(file_path, sr=None)
    
    # Ekstrak 40 MFCC
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfccs_mean = np.mean(mfccs, axis=1)

    # Ekstrak fitur tambahan
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    spectral_contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr))
    spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr))
    tonnetz = np.mean(librosa.feature.tonnetz(y=y, sr=sr))
    zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(y))
    rmse = np.mean(librosa.feature.rms(y=y))

    # Gabungkan semua fitur ke dalam vektor tunggal - menggunakan concatenate untuk kompatibilitas
    features = np.concatenate([mfccs_mean, [spectral_centroid], [spectral_bandwidth], [spectral_contrast], 
                              [spectral_rolloff], [chroma], [tonnetz], [zero_crossing_rate], [rmse]])

    return features, y, sr

# Function untuk memvisualisasikan audio
def visualize_audio(y, sr, title="Waveform Audio"):
    fig, ax = plt.subplots(figsize=(10, 4))
    
    # Kompatibilitas dengan librosa versi lama
    try:
        # Versi librosa yang lebih baru
        librosa.display.waveshow(y, sr=sr, ax=ax)
    except (AttributeError, TypeError):
        # Fallback untuk versi librosa yang lebih lama
        time = np.linspace(0, len(y) / sr, len(y))
        ax.plot(time, y)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude')
    
    ax.set_title(title)
    plt.tight_layout()
    return fig

# Function untuk memvisualisasikan spektogram
def visualize_spectrogram(y, sr, title="Spektogram Audio"):
    fig, ax = plt.subplots(figsize=(10, 4))
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    S_dB = librosa.power_to_db(S, ref=np.max)
    
    # Kompatibilitas dengan librosa versi lama
    try:
        img = librosa.display.specshow(S_dB, x_axis='time', y_axis='mel', sr=sr, fmax=8000, ax=ax)
    except:
        # Fallback manual jika specshow tidak tersedia
        img = ax.imshow(S_dB, aspect='auto', origin='lower', extent=[0, len(y)/sr, 0, sr/2])
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Frequency (Hz)')
    
    try:
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
    except:
        pass  # Skip colorbar jika ada error
        
    ax.set_title(title)
    plt.tight_layout()
    return fig

# Fungsi utama aplikasi
def main():
    # Sidebar untuk pemilihan model
    st.sidebar.title("Pengaturan")
    model_type = st.sidebar.selectbox(
        "Pilih Model",
        ["Random Forest", "CNN-BiLSTM"]
    )
    
    # Informasi tentang model
    st.sidebar.markdown("---")
    st.sidebar.subheader("Tentang Model")
    if model_type == "Random Forest":
        st.sidebar.info("""
        **Random Forest** adalah model machine learning berbasis ensemble 
        yang menggunakan fitur audio yang diekstrak seperti MFCC, spectral 
        centroid, dan bandwidth untuk klasifikasi.
        """)
    else:
        st.sidebar.info("""
        **CNN-BiLSTM** adalah model deep learning yang mengkombinasikan 
        Convolutional Neural Network dan Bidirectional LSTM dengan 
        mekanisme Attention untuk analisis audio yang lebih kompleks.
        """)
    
    # Cek apakah model sudah di-load
    try:
        # Load model sesuai pilihan
        if model_type == "Random Forest":
            model_path = os.path.join(MODELS_FOLDER, "random_forest_model.joblib")
            model = joblib.load(model_path)
            st.sidebar.success(f"✅ Model {model_type} berhasil dimuat")
        else:  # CNN-BiLSTM
            model_path = os.path.join(MODELS_FOLDER, "CNN-BiLSTM_model.h5")
            model = load_model(model_path)
            config_path = os.path.join(MODELS_FOLDER, "cnn_config.joblib")
            config = joblib.load(config_path)
            st.sidebar.success(f"✅ Model {model_type} berhasil dimuat")
    except Exception as e:
        st.sidebar.error(f"❌ Gagal memuat model: {str(e)}")
        st.error("""
        Model tidak ditemukan. Pastikan model telah dilatih dan disimpan di folder 'models'.
        
        Jalankan script latihan model terlebih dahulu!
        """)
        return

    # Upload file audio
    uploaded_file = st.file_uploader("Upload file audio (.wav)", type=["wav"])
    
    if uploaded_file is not None:
        # Tampilkan pesan loading
        with st.spinner("Memproses audio..."):
            # Simpan file sementara
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                audio_path = tmp_file.name

            # Ekstrak fitur
            features, y, sr = extract_features(audio_path)
            
            # Tampilkan informasi audio
            st.subheader("Informasi Audio")
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Sample Rate:** {sr} Hz")
                st.write(f"**Durasi:** {len(y) / sr:.2f} detik")
            with col2:
                st.write(f"**Jumlah Sampel:** {len(y)}")
                st.write(f"**Jumlah Fitur:** {len(features)}")
            
            # Visualisasi audio
            st.subheader("Visualisasi Audio")
            col1, col2 = st.columns(2)
            with col1:
                try:
                    st.pyplot(visualize_audio(y, sr, "Waveform Audio"))
                except Exception as e:
                    st.warning(f"Tidak dapat menampilkan waveform: {str(e)}")
            with col2:
                try:
                    st.pyplot(visualize_spectrogram(y, sr, "Spektogram Audio"))
                except Exception as e:
                    st.warning(f"Tidak dapat menampilkan spektogram: {str(e)}")
            
            # Prediksi berdasarkan model yang dipilih
            st.subheader("Hasil Deteksi")
            
            if model_type == "Random Forest":
                try:
                    # Reshape fitur untuk kompatibilitas
                    features_input = features.reshape(1, -1)
                    
                    # Prediksi dengan Random Forest
                    prediction = model.predict(features_input)[0]
                    proba = model.predict_proba(features_input)[0]
                    
                    # Tampilkan hasil
                    col1, col2 = st.columns(2)
                    with col1:
                        if prediction == 1:
                            st.error(f"⚠️ Audio terdeteksi **PALSU** dengan probabilitas {proba[1]:.2%}")
                        else:
                            st.success(f"✅ Audio terdeteksi **ASLI** dengan probabilitas {proba[0]:.2%}")
                    
                    with col2:
                        # Visualisasi probabilitas
                        fig, ax = plt.subplots(figsize=(6, 4))
                        ax.bar(['Asli', 'Palsu'], [proba[0], proba[1]], color=['green', 'red'])
                        ax.set_ylim(0, 1)
                        ax.set_ylabel('Probabilitas')
                        ax.set_title('Probabilitas Hasil Deteksi')
                        for i, v in enumerate([proba[0], proba[1]]):
                            ax.text(i, v + 0.01, f'{v:.2%}', ha='center')
                        st.pyplot(fig)
                        
                except Exception as e:
                    st.error(f"Error dalam prediksi Random Forest: {str(e)}")
                
            else:  # CNN-BiLSTM
                try:
                    # Reshape data untuk CNN - pastikan kompatibilitas dengan numpy 1.23.5
                    features_reshaped = np.array(features).reshape(1, -1, 1)  # (1, n_features, 1)
                    
                    # Prediksi dengan CNN-BiLSTM
                    prediction_raw = model.predict(features_reshaped, verbose=0)
                    prediction = float(prediction_raw[0][0])  # Konversi eksplisit ke float
                    is_fake = prediction > 0.5
                    
                    # Tampilkan hasil
                    col1, col2 = st.columns(2)
                    with col1:
                        if is_fake:
                            st.error(f"⚠️ Audio terdeteksi **PALSU** dengan probabilitas {prediction:.2%}")
                        else:
                            st.success(f"✅ Audio terdeteksi **ASLI** dengan probabilitas {1-prediction:.2%}")
                    
                    with col2:
                        # Visualisasi probabilitas
                        fig, ax = plt.subplots(figsize=(6, 4))
                        ax.bar(['Asli', 'Palsu'], [1-prediction, prediction], color=['green', 'red'])
                        ax.set_ylim(0, 1)
                        ax.set_ylabel('Probabilitas')
                        ax.set_title('Probabilitas Hasil Deteksi')
                        for i, v in enumerate([1-prediction, prediction]):
                            ax.text(i, v + 0.01, f'{v:.2%}', ha='center')
                        st.pyplot(fig)
                        
                except Exception as e:
                    st.error(f"Error dalam prediksi CNN-BiLSTM: {str(e)}")
            
            # Hapus file sementara
            try:
                os.unlink(audio_path)
            except:
                pass  # Ignore jika gagal menghapus file temp
    
    else:
        # Tampilkan contoh dan petunjuk
        st.info("Upload file audio (.wav) untuk memulai deteksi")
        st.markdown("""
        ### Bagaimana Cara Kerjanya?
        
        1. Upload file audio (.wav)
        2. Aplikasi akan mengekstrak fitur audio (MFCC, spectral features, dll.)
        3. Model AI akan menganalisis fitur tersebut
        4. Hasil klasifikasi (Asli/Palsu) akan ditampilkan
        
        ### Tips:
        - Gunakan audio berkualitas baik untuk hasil terbaik
        - Model bekerja lebih baik dengan audio berdurasi 3-10 detik
        
        ### Kompatibilitas:
        - Compatible dengan NumPy 1.23.5
        - Compatible dengan TensorFlow 2.12.0
        """)

if __name__ == "__main__":
    main()