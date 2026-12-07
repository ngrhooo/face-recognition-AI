import hashlib

from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from PIL import Image, ImageOps


# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "fer2013_cnn.keras"

REPORT_PATH = BASE_DIR / "models" / "classification_report.csv"

CLASSES = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]

EMOJIS = {
    "Angry": "😠",
    "Disgust": "🤢",
    "Fear": "😨",
    "Happy": "😊",
    "Neutral": "😐",
    "Sad": "😢",
    "Surprise": "😲"
}

DISPLAY_NAMES = {
    "Angry": "Marah",
    "Disgust": "Jijik",
    "Fear": "Takut",
    "Happy": "Senang",
    "Neutral": "Netral",
    "Sad": "Sedih",
    "Surprise": "Terkejut"
}

THEME_ACCENT = "#dc2626"

IMG_SIZE = 48


# ==========================================
# 2. KONFIGURASI HALAMAN + TEMA WEBSITE
# ==========================================

st.set_page_config(
    page_title="FER Studio — Facial Expression Recognition",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="auto"
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --ink: #1a1112;
    --muted: #6b5b5d;
    --line: #ecdcdd;
    --surface: #ffffff;
    --canvas: #fdf7f7;
    --primary: #dc2626;
    --primary-soft: #fef2f2;
    --radius: 20px;
}

html, body, .stApp {
    font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, sans-serif;
}

.stApp {
    background:
        radial-gradient(1100px 520px at 8% -10%, #fee2e2 0%, rgba(254, 226, 226, 0) 60%),
        radial-gradient(900px 480px at 100% 0%, #ffe4e6 0%, rgba(255, 228, 230, 0) 55%),
        var(--canvas);
}

[data-testid="stHeader"] {
    background: rgba(253, 247, 247, 0.78);
    backdrop-filter: blur(10px);
}

[data-testid="stToolbar"], #MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1160px;
    padding-top: 4.75rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: var(--ink);
    letter-spacing: -0.02em;
}

/* ---------- HERO ---------- */

.hero {
    position: relative;
    overflow: hidden;
    border-radius: 28px;
    padding: 46px 44px;
    background:
        radial-gradient(520px 260px at 88% 0%, rgba(248, 113, 113, 0.42), transparent 70%),
        radial-gradient(420px 260px at 100% 100%, rgba(225, 29, 72, 0.28), transparent 70%),
        linear-gradient(135deg, #170a0e 0%, #3f0d16 58%, #7f1d1d 100%);
    box-shadow: 0 28px 60px -28px rgba(69, 10, 10, 0.62);
    color: #ffffff;
}

.hero::after {
    content: "";
    position: absolute;
    right: -90px;
    top: -90px;
    width: 280px;
    height: 280px;
    border-radius: 50%;
    border: 1px solid rgba(255, 255, 255, 0.16);
    box-shadow: 0 0 0 34px rgba(255, 255, 255, 0.04);
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 14px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.18);
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #fee2e2;
}

.hero-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #4ade80;
    box-shadow: 0 0 0 4px rgba(74, 222, 128, 0.18);
}

.hero h1 {
    position: relative;
    z-index: 1;
    margin: 20px 0 12px 0;
    font-size: clamp(2rem, 4.4vw, 3.15rem);
    line-height: 1.08;
    font-weight: 800;
    color: #ffffff;
    max-width: 640px;
}

.hero h1 span {
    background: linear-gradient(90deg, #fca5a5, #fecdd3);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero p {
    position: relative;
    z-index: 1;
    margin: 0;
    max-width: 560px;
    font-size: 1.02rem;
    line-height: 1.7;
    color: rgba(254, 226, 226, 0.82);
}

.hero-chips {
    position: relative;
    z-index: 1;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 24px;
}

.hero-chips span {
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.14);
    font-size: 0.78rem;
    font-weight: 500;
    color: #fee2e2;
}

/* ---------- STATISTIK ---------- */

.stat-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin: 20px 0 8px 0;
}

.stat {
    background: rgba(255, 255, 255, 0.82);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 16px 18px;
    box-shadow: 0 8px 24px -18px rgba(69, 10, 10, 0.28);
}

.stat-value {
    display: block;
    font-size: 1.35rem;
    font-weight: 800;
    color: var(--ink);
    letter-spacing: -0.03em;
}

.stat-label {
    display: block;
    margin-top: 2px;
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--muted);
}

/* ---------- JUDUL SEKSI ---------- */

.section-head {
    margin: 34px 0 14px 0;
}

.section-head .eyebrow {
    display: block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--primary);
    margin-bottom: 6px;
}

.section-head h2 {
    margin: 0 0 4px 0;
    font-size: 1.55rem;
    font-weight: 800;
}

.section-head p {
    margin: 0;
    font-size: 0.92rem;
    color: var(--muted);
    line-height: 1.6;
}

/* ---------- KARTU STREAMLIT ---------- */

.st-key-card_input,
.st-key-card_guide,
.st-key-card_photo,
.st-key-card_prediction,
.st-key-card_chart,
.st-key-card_detail {
    background: var(--surface);
    border: 1px solid var(--line) !important;
    border-radius: var(--radius) !important;
    padding: 1.05rem 1.15rem !important;
    box-shadow: 0 18px 44px -32px rgba(69, 10, 10, 0.38);
}

.card-head {
    margin: 2px 0 12px 0;
}

.card-head .card-eyebrow {
    display: block;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #a08b8e;
    margin-bottom: 3px;
}

.card-head h3 {
    margin: 0;
    font-size: 1.02rem;
    font-weight: 700;
}

/* ---------- INPUT ---------- */

[data-testid="stButtonGroup"] {
    background: #f8f0f0;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 4px;
    gap: 4px;
}

[data-testid="stButtonGroup"] button[data-variant="segmented_control"],
[data-testid="stButtonGroup"] button[data-variant="segmented_controlActive"] {
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    color: #7a686a !important;
    background: transparent !important;
    box-shadow: none !important;
}

[data-testid="stButtonGroup"] button[data-selected] {
    background: #ffffff !important;
    color: #991b1b !important;
    box-shadow: 0 3px 10px -2px rgba(127, 29, 29, 0.2) !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: #fff8f8;
    border: 1.5px dashed #fecaca;
    border-radius: 16px;
    padding: 18px;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #f87171;
    background: #fff1f2;
}

.stButton > button {
    border-radius: 12px;
    font-weight: 700;
    padding: 0.62rem 1.1rem;
    border: 1px solid var(--line);
}

.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #ef4444, #b91c1c);
    border: none;
    box-shadow: 0 12px 24px -12px rgba(185, 28, 28, 0.65);
}

.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: linear-gradient(135deg, #dc2626, #991b1b);
    transform: translateY(-1px);
}

/* ---------- PANDUAN + LEGENDA ---------- */

.guide-item {
    display: flex;
    gap: 12px;
    padding: 10px 0;
    border-bottom: 1px dashed #f5e7e8;
}

.guide-item:last-child {
    border-bottom: none;
}

.guide-icon {
    flex: 0 0 30px;
    width: 30px;
    height: 30px;
    display: grid;
    place-items: center;
    border-radius: 9px;
    background: var(--primary-soft);
    color: var(--primary);
    font-size: 0.72rem;
    font-weight: 800;
}

.guide-text strong {
    display: block;
    font-size: 0.86rem;
    color: #2a1c1e;
}

.guide-text span {
    display: block;
    font-size: 0.78rem;
    color: var(--muted);
    line-height: 1.5;
}

.legend-title {
    margin: 18px 0 8px 0;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #a08b8e;
}

.legend {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}

.legend span {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 5px 10px;
    border-radius: 999px;
    background: #fff8f8;
    border: 1px solid #f3e3e4;
    font-size: 0.76rem;
    font-weight: 600;
    color: #5b4a4c;
}

/* ---------- HASIL PREDIKSI ---------- */

.prediction {
    position: relative;
    overflow: hidden;
    border-radius: 18px;
    padding: 22px 22px 18px 22px;
    background:
        radial-gradient(320px 160px at 100% 0%, color-mix(in srgb, var(--accent) 22%, transparent), transparent 70%),
        #fffbfb;
    border: 1px solid #f3e4e6;
}

.prediction-kicker {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #a08b8e;
}

.prediction-emoji {
    font-size: 3.4rem;
    line-height: 1;
    margin: 10px 0 6px 0;
}

.prediction-name {
    font-size: 1.9rem;
    font-weight: 800;
    color: var(--ink);
    letter-spacing: -0.03em;
}

.prediction-en {
    margin-top: 2px;
    font-size: 0.82rem;
    color: var(--muted);
}

.confidence-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-top: 18px;
    font-size: 0.8rem;
    color: #6b5b5d;
}

.confidence-head b {
    font-size: 1.02rem;
    color: var(--ink);
}

.confidence-track {
    margin-top: 7px;
    height: 9px;
    border-radius: 999px;
    background: #f1e6e7;
    overflow: hidden;
}

.confidence-fill {
    height: 100%;
    border-radius: 999px;
}

.prediction-foot {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-top: 14px;
    font-size: 0.76rem;
    color: var(--muted);
}

.prediction-badge {
    padding: 5px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
}

.badge-high {
    background: #dcfce7;
    color: #15803d;
}

.badge-mid {
    background: #fef3c7;
    color: #b45309;
}

.badge-low {
    background: #fee2e2;
    color: #b91c1c;
}

.result-note {
    margin-top: 10px;
    font-size: 0.74rem;
    line-height: 1.55;
    color: #a08b8e;
}

/* ---------- SIDEBAR ---------- */

[data-testid="stSidebar"] {
    background:
        radial-gradient(420px 260px at 0% 0%, rgba(220, 38, 38, 0.24), transparent 70%),
        linear-gradient(180deg, #14070a 0%, #1f0b11 100%);
    border-right: 1px solid rgba(255, 255, 255, 0.06);
}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 1.4rem;
}

.sb {
    color: #f2e4e5;
    padding: 0 4px;
}

.sb-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 18px;
}

.sb-logo {
    width: 42px;
    height: 42px;
    display: grid;
    place-items: center;
    border-radius: 13px;
    background: linear-gradient(135deg, #ef4444, #991b1b);
    font-size: 1.3rem;
    box-shadow: 0 10px 24px -12px rgba(220, 38, 38, 0.85);
}

.sb-name {
    font-size: 1rem;
    font-weight: 800;
    letter-spacing: -0.02em;
}

.sb-sub {
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #a08b8e;
}

.sb-divider {
    height: 1px;
    background: rgba(255, 255, 255, 0.08);
    margin: 18px 0;
}

.sb-label {
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #f87171;
    margin-bottom: 8px;
}

.sb-text {
    font-size: 0.82rem;
    line-height: 1.65;
    color: #dcc9cb;
}

.sb-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-top: 12px;
}

.sb-cell {
    background: rgba(255, 255, 255, 0.045);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 12px;
    padding: 10px 12px;
}

.sb-cell b {
    display: block;
    font-size: 0.92rem;
    color: #ffffff;
}

.sb-cell span {
    font-size: 0.68rem;
    color: #a08b8e;
}

.sb-class {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 7px 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    font-size: 0.82rem;
    color: #dcc9cb;
}

.sb-class:last-child {
    border-bottom: none;
}

.sb-class em {
    font-style: normal;
    color: #8a7477;
    font-size: 0.72rem;
}

.sb-note {
    margin-top: 18px;
    padding: 12px 14px;
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.045);
    border: 1px solid rgba(255, 255, 255, 0.07);
    font-size: 0.74rem;
    line-height: 1.6;
    color: #a08b8e;
}

/* ---------- FOOTER ---------- */

.site-footer {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-top: 38px;
    padding-top: 22px;
    border-top: 1px solid var(--line);
    font-size: 0.78rem;
    color: var(--muted);
}

.site-footer strong {
    color: #5b4a4c;
}

/* ---------- RESPONSIF ---------- */

@media (max-width: 820px) {
    .block-container {
        padding-top: 4rem;
    }

    .hero {
        padding: 32px 24px;
        border-radius: 22px;
    }

    .stat-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
</style>
"""

def render_html(markup):
    """Render raw HTML safely inside Streamlit's Markdown engine."""
    cleaned = "\n".join(
        line.strip() for line in markup.strip().splitlines()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


render_html(CSS)


# ==========================================
# 3. MEMUAT MODEL CNN
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_test_accuracy():

    try:
        report = pd.read_csv(REPORT_PATH, index_col=0)
        return float(report.loc["accuracy", "precision"]) * 100

    except Exception:
        return None


@st.cache_resource
def load_face_detector():

    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    detector = cv2.CascadeClassifier(cascade_path)

    if detector.empty():
        raise RuntimeError("Gagal memuat Haar Cascade.")

    return detector


# ==========================================
# 4. FACE DETECTION + PREPROCESSING
# ==========================================

def detect_face(image_rgb):

    detector = load_face_detector()

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    face_count = len(faces)

    if face_count == 0:
        return None, None, 0

    # Memilih wajah dengan area terbesar
    x, y, w, h = max(
        faces,
        key=lambda face: face[2] * face[3]
    )

    # Menambahkan sedikit margin di sekitar wajah
    margin_x = int(w * 0.15)
    margin_y = int(h * 0.15)

    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)

    x2 = min(image_rgb.shape[1], x + w + margin_x)
    y2 = min(image_rgb.shape[0], y + h + margin_y)

    face = image_rgb[y1:y2, x1:x2]

    return face, (x, y, w, h), face_count


def preprocess_face(face):

    # RGB menjadi grayscale
    gray = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)

    # Resize menjadi 48x48
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))

    # Normalisasi 0-1
    normalized = resized.astype("float32") / 255.0

    # Menambahkan dimensi batch dan channel
    input_image = normalized.reshape(1, IMG_SIZE, IMG_SIZE, 1)

    return input_image, resized


def predict_expression(face):

    input_image, processed_image = preprocess_face(face)

    predictions = model.predict(input_image, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    predicted_class = CLASSES[predicted_index]

    confidence = float(predictions[predicted_index])

    return (
        predicted_class,
        confidence,
        predictions,
        processed_image
    )


def annotate_image(image_rgb, coordinates, predicted_class, confidence):

    annotated = image_rgb.copy()

    x, y, w, h = coordinates

    color = (220, 38, 38)

    cv2.rectangle(
        annotated,
        (x, y),
        (x + w, y + h),
        color,
        3
    )

    label = (
        f"{DISPLAY_NAMES[predicted_class]} "
        f"{confidence * 100:.0f}%"
    )

    scale = max(0.5, min(1.1, image_rgb.shape[1] / 900))
    thickness = max(1, int(scale * 2))

    (text_w, text_h), baseline = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        thickness
    )

    box_top = max(0, y - text_h - baseline - 14)

    cv2.rectangle(
        annotated,
        (x, box_top),
        (x + text_w + 18, y),
        color,
        -1
    )

    cv2.putText(
        annotated,
        label,
        (x + 9, y - baseline - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )

    return annotated


def analyze_image(image_rgb):

    face, coordinates, face_count = detect_face(image_rgb)

    if face is None:
        return None

    (
        predicted_class,
        confidence,
        probabilities,
        processed_image
    ) = predict_expression(face)

    annotated_image = annotate_image(
        image_rgb,
        coordinates,
        predicted_class,
        confidence
    )

    return {
        "annotated": annotated_image,
        "face": face,
        "processed": processed_image,
        "predicted": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities,
        "face_count": face_count
    }


# ==========================================
# 5. KOMPONEN TAMPILAN
# ==========================================

def render_hero(test_accuracy):

    accuracy_text = (
        f"{test_accuracy:.1f}%".replace(".", ",")
        if test_accuracy is not None
        else "CNN"
    )

    accuracy_label = (
        "Akurasi data uji"
        if test_accuracy is not None
        else "Arsitektur model"
    )

    render_html(
        f"""
<div class="hero">
    <span class="hero-badge"><span class="hero-dot"></span> Live demo · CNN FER-2013</span>
    <h1>Kenali ekspresi wajah <span>dalam sekejap.</span></h1>
    <p>
        Unggah foto atau ambil gambar lewat kamera. Model convolutional neural
        network akan mendeteksi wajah dan memetakan ekspresinya ke dalam tujuh
        kategori emosi.
    </p>
    <div class="hero-chips">
        <span>TensorFlow</span>
        <span>OpenCV</span>
        <span>Streamlit</span>
        <span>FER-2013</span>
    </div>
</div>
<div class="stat-strip">
    <div class="stat"><span class="stat-value">7</span><span class="stat-label">Kelas ekspresi</span></div>
    <div class="stat"><span class="stat-value">48 × 48</span><span class="stat-label">Ukuran input model</span></div>
    <div class="stat"><span class="stat-value">{accuracy_text}</span><span class="stat-label">{accuracy_label}</span></div>
    <div class="stat"><span class="stat-value">3 blok</span><span class="stat-label">Konvolusi CNN</span></div>
</div>
        """
    )


def render_section(eyebrow, title, description):
    render_html(
        f"""
<div class="section-head">
    <span class="eyebrow">{eyebrow}</span>
    <h2>{title}</h2>
    <p>{description}</p>
</div>
        """
    )


def render_sidebar(test_accuracy):

    accuracy_row = (
        f"<div class='sb-cell'><b>{test_accuracy:.1f}%</b><span>Akurasi uji</span></div>".replace(".", ",")
        if test_accuracy is not None
        else "<div class='sb-cell'><b>CNN</b><span>Arsitektur</span></div>"
    )

    class_rows = "".join(
        f"<div class='sb-class'><span>{EMOJIS[name]} {DISPLAY_NAMES[name]}</span><em>{name}</em></div>"
        for name in CLASSES
    )

    with st.sidebar:
        render_html(
            f"""
<div class="sb">
    <div class="sb-brand">
        <div class="sb-logo">😊</div>
        <div>
            <div class="sb-name">FER Studio</div>
            <div class="sb-sub">Facial Expression Recognition</div>
        </div>
    </div>

    <div class="sb-divider"></div>

    <div class="sb-label">Tentang model</div>
    <div class="sb-text">
        Klasifikasi tujuh ekspresi wajah menggunakan CNN yang dilatih pada
        dataset FER-2013.
    </div>

    <div class="sb-grid">
        <div class="sb-cell"><b>48 × 48</b><span>Grayscale</span></div>
        <div class="sb-cell"><b>7</b><span>Kelas output</span></div>
        {accuracy_row}
        <div class="sb-cell"><b>3</b><span>Blok konvolusi</span></div>
    </div>

    <div class="sb-divider"></div>

    <div class="sb-label">Kelas ekspresi</div>
    {class_rows}

    <div class="sb-note">
        Hasil prediksi adalah keluaran statistik model, bukan diagnosis
        kondisi emosional seseorang.
    </div>
</div>
            """
        )


def render_guide_card():

    with st.container(key="card_guide"):

        render_html(
            """
<div class="card-head">
    <span class="card-eyebrow">Panduan</span>
    <h3>Agar hasil lebih akurat</h3>
</div>

<div class="guide-item">
    <div class="guide-icon">01</div>
    <div class="guide-text">
        <strong>Satu wajah, jelas terlihat</strong>
        <span>Pastikan wajah tidak terpotong dan menghadap kamera.</span>
    </div>
</div>
<div class="guide-item">
    <div class="guide-icon">02</div>
    <div class="guide-text">
        <strong>Pencahayaan cukup</strong>
        <span>Hindari bayangan berat atau cahaya yang terlalu terang.</span>
    </div>
</div>
<div class="guide-item">
    <div class="guide-icon">03</div>
    <div class="guide-text">
        <strong>Tanpa aksesori penutup</strong>
        <span>Masker, kacamata gelap, atau tangan dapat mengganggu deteksi.</span>
    </div>
</div>

<div class="legend-title">Kategori emosi</div>
<div class="legend">
    <span>😠 Marah</span>
    <span>🤢 Jijik</span>
    <span>😨 Takut</span>
    <span>😊 Senang</span>
    <span>😐 Netral</span>
    <span>😢 Sedih</span>
    <span>😲 Terkejut</span>
</div>
            """
        )


def build_probability_chart(result):

    predicted = result["predicted"]

    chart_df = pd.DataFrame({
        "Ekspresi": [DISPLAY_NAMES[name] for name in CLASSES],
        "Probabilitas": result["probabilities"] * 100
    })

    predicted_label = DISPLAY_NAMES[predicted]

    base = alt.Chart(chart_df)

    bars = base.mark_bar(
        cornerRadiusEnd=5,
        height=20
    ).encode(
        y=alt.Y(
            "Ekspresi:N",
            sort="-x",
            title=None,
            axis=alt.Axis(
                labelFontSize=12,
                labelColor="#6b5b5d",
                labelFontWeight=600,
                ticks=False,
                domain=False
            )
        ),
        x=alt.X(
            "Probabilitas:Q",
            title=None,
            scale=alt.Scale(domain=[0, 100]),
            axis=alt.Axis(
                grid=True,
                gridColor="#f6eaec",
                tickCount=5,
                labelFontSize=11,
                labelColor="#a08b8e",
                domain=False,
                ticks=False
            )
        ),
        color=alt.condition(
            alt.datum.Ekspresi == predicted_label,
            alt.value(THEME_ACCENT),
            alt.value("#f0dfe1")
        ),
        tooltip=[
            alt.Tooltip("Ekspresi:N", title="Ekspresi"),
            alt.Tooltip("Probabilitas:Q", title="Probabilitas (%)", format=".2f")
        ]
    )

    labels = base.mark_text(
        align="left",
        dx=6,
        fontSize=11,
        fontWeight=600,
        color="#8a7477"
    ).encode(
        y=alt.Y("Ekspresi:N", sort="-x"),
        x=alt.X("Probabilitas:Q", scale=alt.Scale(domain=[0, 100])),
        text=alt.Text("Probabilitas:Q", format=".1f")
    )

    return (bars + labels).properties(height=286).configure_view(
        stroke=None
    ).configure_axis(
        labelLimit=120
    )


def render_result(result):

    predicted = result["predicted"]
    confidence = result["confidence"]
    confidence_pct = confidence * 100
    accent = THEME_ACCENT
    emoji = EMOJIS[predicted]
    display_name = DISPLAY_NAMES[predicted]

    if confidence_pct >= 80:
        badge_class = "badge-high"
        badge_text = "Keyakinan tinggi"
    elif confidence_pct >= 55:
        badge_class = "badge-mid"
        badge_text = "Keyakinan sedang"
    else:
        badge_class = "badge-low"
        badge_text = "Keyakinan rendah"

    render_section(
        "02 · Hasil",
        "Hasil analisis",
        "Wajah berhasil dideteksi dan diproses oleh model CNN."
    )

    left, right = st.columns([1.15, 1], gap="large")

    with left:

        with st.container(key="card_photo"):

            render_html(
                """
<div class="card-head">
    <span class="card-eyebrow">Frame terdeteksi</span>
    <h3>Gambar &amp; bounding box</h3>
</div>
                """
            )

            st.image(
                result["annotated"],
                width="stretch"
            )

            st.caption(
                f"Kotak ungu menandai wajah yang dianalisis. "
                f"{result['face_count']} wajah terdeteksi pada gambar."
            )

    with right:

        with st.container(key="card_prediction"):

            render_html(
                f"""
<div class="prediction" style="--accent: {accent};">
    <div class="prediction-kicker">Ekspresi dominan</div>
    <div class="prediction-emoji">{emoji}</div>
    <div class="prediction-name">{display_name}</div>
    <div class="prediction-en">{predicted} · probabilitas model</div>

    <div class="confidence-head">
        <span>Keyakinan model</span>
        <b>{confidence_pct:.2f}%</b>
    </div>
    <div class="confidence-track">
        <div class="confidence-fill" style="width: {confidence_pct:.2f}%; background: {accent};"></div>
    </div>

    <div class="prediction-foot">
        <span class="prediction-badge {badge_class}">{badge_text}</span>
        <span>{result['face_count']} wajah terdeteksi</span>
    </div>
    <div class="result-note">
        Skor ini merupakan probabilitas keluaran model, bukan kepastian
        kondisi emosional seseorang.
    </div>
</div>
                """
            )

    chart_col, detail_col = st.columns([1.35, 1], gap="large")

    with chart_col:

        with st.container(key="card_chart"):

            render_html(
                """
<div class="card-head">
    <span class="card-eyebrow">Distribusi</span>
    <h3>Probabilitas setiap ekspresi</h3>
</div>
                """
            )

            st.altair_chart(
                build_probability_chart(result),
                width="stretch"
            )

    with detail_col:

        with st.container(key="card_detail"):

            render_html(
                """
<div class="card-head">
    <span class="card-eyebrow">Rincian</span>
    <h3>Perbandingan skor</h3>
</div>
                """
            )

            detail_df = pd.DataFrame({
                "Ekspresi": [
                    f"{EMOJIS[name]} {DISPLAY_NAMES[name]}"
                    for name in CLASSES
                ],
                "Probabilitas (%)": result["probabilities"] * 100
            }).sort_values(
                "Probabilitas (%)",
                ascending=False
            )

            st.dataframe(
                detail_df,
                hide_index=True,
                width="stretch",
                height=286,
                column_config={
                    "Probabilitas (%)": st.column_config.ProgressColumn(
                        "Probabilitas (%)",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100
                    )
                }
            )

    with st.expander("Lihat gambar preprocessing"):

        crop_col, processed_col = st.columns(2)

        with crop_col:
            st.image(
                result["face"],
                caption="Crop wajah",
                width=200
            )

        with processed_col:
            st.image(
                result["processed"],
                caption="Grayscale 48 × 48 piksel",
                clamp=True,
                width=200
            )


# ==========================================
# 6. RENDER HALAMAN
# ==========================================

test_accuracy = load_test_accuracy()

render_hero(test_accuracy)
render_sidebar(test_accuracy)

with st.spinner("Memuat model CNN..."):
    try:
        model = load_model()
    except Exception as error:
        st.error(f"Gagal memuat model: {error}")
        st.stop()


# ==========================================
# 7. INPUT GAMBAR
# ==========================================

render_section(
    "01 · Input",
    "Mulai analisis",
    "Pilih sumber gambar, lalu jalankan deteksi ekspresi."
)

input_col, guide_col = st.columns([1.25, 0.9], gap="large")

with input_col:

    with st.container(key="card_input"):

        method = st.segmented_control(
            "Sumber gambar",
            ["Unggah gambar", "Webcam"],
            default="Unggah gambar",
            label_visibility="collapsed"
        )

        if method is None:
            method = "Unggah gambar"

        image_rgb = None
        signature = None
        run_detection = False

        if method == "Unggah gambar":

            uploaded_file = st.file_uploader(
                "Pilih gambar wajah",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed"
            )

            if uploaded_file is not None:

                raw_bytes = uploaded_file.getvalue()

                signature = "upload:" + hashlib.md5(raw_bytes).hexdigest()

                image = ImageOps.exif_transpose(
                    Image.open(uploaded_file)
                ).convert("RGB")

                image_rgb = np.array(image)

                st.image(
                    image,
                    caption="Pratinjau gambar",
                    width="stretch"
                )

                run_detection = st.button(
                    "Deteksi ekspresi",
                    type="primary",
                    width="stretch"
                )

        else:

            camera_image = st.camera_input(
                "Ambil foto wajah menggunakan kamera",
                label_visibility="collapsed"
            )

            if camera_image is not None:

                raw_bytes = camera_image.getvalue()

                signature = "camera:" + hashlib.md5(raw_bytes).hexdigest()

                image = ImageOps.exif_transpose(
                    Image.open(camera_image)
                ).convert("RGB")

                image_rgb = np.array(image)

                run_detection = True

        # Reset hasil ketika sumber gambar berubah
        if signature is not None:

            if st.session_state.get("input_signature") != signature:

                st.session_state["input_signature"] = signature
                st.session_state.pop("analysis", None)
                st.session_state.pop("analysis_error", None)

        elif st.session_state.get("input_signature") is not None:

            st.session_state.pop("input_signature", None)
            st.session_state.pop("analysis", None)
            st.session_state.pop("analysis_error", None)

with guide_col:
    render_guide_card()


# ==========================================
# 8. JALANKAN PREDIKSI
# ==========================================

if method == "Webcam" and image_rgb is not None:

    if (
        st.session_state.get("analysis") is None
        and not st.session_state.get("analysis_error")
    ):
        run_detection = True

if image_rgb is not None and run_detection:

    with st.spinner("Mendeteksi wajah dan menjalankan model..."):

        try:

            result = analyze_image(image_rgb)

            if result is None:

                st.session_state["analysis"] = None
                st.session_state["analysis_error"] = (
                    "Wajah tidak terdeteksi. Gunakan gambar dengan wajah "
                    "yang terlihat jelas dan menghadap kamera."
                )

            else:

                st.session_state["analysis"] = result
                st.session_state.pop("analysis_error", None)

        except Exception as error:

            st.session_state["analysis"] = None
            st.session_state["analysis_error"] = (
                f"Terjadi kesalahan saat menganalisis gambar: {error}"
            )


# ==========================================
# 9. TAMPILKAN HASIL
# ==========================================

analysis = st.session_state.get("analysis")
analysis_error = st.session_state.get("analysis_error")

if analysis:
    render_result(analysis)
elif analysis_error:
    st.warning(analysis_error, icon="⚠️")
else:
    st.info(
        "Belum ada hasil. Unggah gambar wajah atau ambil foto lewat webcam "
        "untuk memulai analisis.",
        icon="💡"
    )


# ==========================================
# 10. FOOTER
# ==========================================

render_html(
    """
<div class="site-footer">
    <span><strong>FER Studio</strong> · Facial Expression Recognition</span>
    <span>CNN + TensorFlow + OpenCV + Streamlit · Dataset FER-2013</span>
</div>
    """
)

