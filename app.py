import sys
sys.path.insert(0, ".")
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import streamlit as st
from pathlib import Path
from streamlit_drawable_canvas import st_canvas
import joblib

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✍️",
    layout="wide",
)

st.markdown("""
<style>
.main { background-color: #0E1117; }
[data-testid="stSidebar"] { background-color: #1A1D27; }
.result-box {
    background: linear-gradient(135deg,#1a1a2e,#16213e);
    border: 2px solid #4361ee;
    border-radius: 14px;
    padding: 24px;
    text-align: center;
}
.stButton > button {
    background: linear-gradient(135deg,#4361ee,#7209b7);
    color: white; border: none;
    border-radius: 10px;
    padding: 0.6rem 2rem;
    font-size: 1rem;
    font-weight: 700;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_model():
    model  = joblib.load("models/digit_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    meta   = json.load(open("models/model_metadata.json"))
    return model, scaler, meta

def main():
    # Header
    col1, col2 = st.columns([1, 8])
    with col1:
        st.markdown(
            "<h1 style='font-size:3rem;margin:0'>✍️</h1>",
            unsafe_allow_html=True)
    with col2:
        st.markdown(
            "<h1 style='margin:0;font-size:2rem'>"
            "Handwritten Digit Recognition</h1>",
            unsafe_allow_html=True)
        st.markdown(
            "<p style='color:#9aa0b4'>Draw a digit (0-9) "
            "and CNN model will predict it!</p>",
            unsafe_allow_html=True)
    st.markdown("---")

    try:
        model, scaler, meta = load_model()
    except FileNotFoundError:
        st.error("Model not found! Run: python src/train.py")
        st.stop()

    best_name = meta.get('best_model', 'Model')
    metrics   = meta.get('metrics', {})

    with st.expander("🔬 Model Details", expanded=False):
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Accuracy",  f"{metrics.get('accuracy',0):.4f}")
        c2.metric("Precision", f"{metrics.get('precision',0):.4f}")
        c3.metric("Recall",    f"{metrics.get('recall',0):.4f}")
        c4.metric("F1-Score",  f"{metrics.get('f1',0):.4f}")
        st.caption(f"*Algorithm:* {best_name}")

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([1, 1])

    with left:
        st.markdown("### 🎨 Draw Here")
        st.markdown(
            "Draw a digit (0-9) in the black canvas below:")

        canvas = st_canvas(
            fill_color   = "black",
            stroke_width = 20,
            stroke_color = "white",
            background_color = "black",
            height = 280,
            width  = 280,
            drawing_mode = "freedraw",
            key = "canvas",
        )

        col_a, col_b = st.columns(2)
        with col_a:
            predict_btn = st.button("🔍 Predict Digit")
        with col_b:
            clear_btn = st.button("🗑️ Clear Canvas")

    with right:
        st.markdown("### 📊 Prediction Result")

        if predict_btn and canvas.image_data is not None:
            # Process canvas image
            img = canvas.image_data
            # Convert to grayscale simplified
            gray = np.mean(img[:,:,:3], axis=2)
            # Resize to 8x8
            from skimage.transform import resize
            resized = resize(gray, (8,8), anti_aliasing=True)
            pixels  = (resized * 255).flatten()

            # Predict
            pixels_scaled = scaler.transform([pixels])
            pred   = model.predict(pixels_scaled)[0]
            proba  = model.predict_proba(pixels_scaled)[0]
            conf   = round(float(proba[pred])*100, 1)

            # Top 3
            top3_idx = np.argsort(proba)[::-1][:3]

            # Result display
            color = "#4361EE" if conf > 70 else "#ffd600"
            st.markdown(f"""
            <div class="result-box">
                <div style="font-size:8rem;font-weight:900;
                    color:{color};line-height:1">
                    {pred}
                </div>
                <div style="font-size:1.5rem;color:#9aa0b4;
                    margin-top:8px">
                    Predicted Digit
                </div>
                <div style="font-size:2rem;color:{color};
                    font-weight:700;margin-top:8px">
                    {conf}% Confidence
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("#### 🎯 Top 3 Predictions")
            for i in top3_idx:
                bar_color = "#4361EE" if i == pred else "#333"
                st.markdown(
                    f"*Digit {i}* — "
                    f"{round(proba[i]*100,1)}%")
                st.progress(float(proba[i]))

        elif predict_btn:
            st.warning("Please draw a digit first!")
        else:
            st.markdown("""
            <div style="height:250px;display:flex;
                flex-direction:column;
                align-items:center;justify-content:center;
                border:2px dashed #2a2a4e;border-radius:12px;
                color:#333">
                <div style="font-size:4rem">✍️</div>
                <div style="font-size:1rem;margin-top:10px">
                    Draw & click Predict
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Dataset info
    if Path('data/digit_data.csv').exists():
        import pandas as pd
        df = pd.read_csv('data/digit_data.csv')
        st.markdown("---")
        st.markdown("#### 📈 Dataset Overview")
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Total Images",  f"{len(df):,}")
        c2.metric("Classes",       "10 (0-9)")
        c3.metric("Features",      "64 pixels")
        c4.metric("Per Class",     f"~{len(df)//10}")

if __name__ == "__main__":
    main()