import streamlit as st
from ultralytics import YOLO
from PIL import Image
import pandas as pd
import time
import numpy as np

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Smart Construction Safety Monitoring",
    page_icon="🦺",
    layout="wide"
)

# =====================================================
# DARK THEME
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #0f172a;
    color: white;
}

section[data-testid="stSidebar"]{
    background-color: #111827;
}

h1,h2,h3,h4,h5,h6,p,label {
    color:white !important;
}

.metric-card{
    background:#1e293b;
    padding:20px;
    border-radius:15px;
    text-align:center;
    border:1px solid #334155;
}

.project-title{
    font-size:40px;
    font-weight:bold;
    color:#f59e0b;
}

.project-subtitle{
    color:#cbd5e1;
    font-size:18px;
}

.card{
    background:#1e293b;
    padding:20px;
    border-radius:15px;
    border:1px solid #334155;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():
    return YOLO("model/best.pt")

model = load_model()

# =====================================================
# SESSION STATE
# =====================================================

if "total_tested" not in st.session_state:
    st.session_state.total_tested = 0

if "avg_confidence" not in st.session_state:
    st.session_state.avg_confidence = []

if "inference_times" not in st.session_state:
    st.session_state.inference_times = []

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("🦺 Navigation")

menu = st.sidebar.radio(
    "Menu",
    [
        "🏠 Home",
        "📷 Prediction",
        "📊 Statistics"
    ]
)

# =====================================================
# HOME PAGE
# =====================================================

if menu == "🏠 Home":

    st.markdown("""
    <div class="project-title">
    🦺 Smart Construction Safety Monitoring System Using YOLOv8
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="project-subtitle">
    Artificial Intelligence for Personal Protective Equipment Detection
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    col1,col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="card">
        <h3>👨‍🎓 Student Information</h3>
        <p><b>Name:</b> Ghazi Fadhlullah</p>
        <p><b>NIM:</b> 2311532012</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
        <h3>📄 Project Description</h3>
        <p>
        This application uses YOLOv8 object detection
        to identify Personal Protective Equipment (PPE)
        such as helmets, safety vests, gloves,
        goggles, and masks on construction workers.
        </p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.info("""
    Features:
    • Image Upload
    • Webcam Detection
    • PPE Object Detection
    • Confidence Score
    • Statistics Dashboard
    """)

# =====================================================
# PREDICTION PAGE
# =====================================================

elif menu == "📷 Prediction":

    st.title("📷 PPE Prediction")

    prediction_type = st.radio(
        "Select Input",
        ["Upload Image", "Webcam"]
    )

    image = None

    if prediction_type == "Upload Image":

        uploaded_file = st.file_uploader(
            "Upload Image",
            type=["jpg","jpeg","png"]
        )

        if uploaded_file:
            image = Image.open(uploaded_file)

    else:

        webcam_file = st.camera_input(
            "Take a Picture"
        )

        if webcam_file:
            image = Image.open(webcam_file)

    if image is not None:

        col1,col2 = st.columns(2)

        with col1:

            st.subheader("Original Image")

            st.image(
                image,
                use_container_width=True
            )

        start_time = time.time()

        results = model(image)

        inference_time = (
            time.time() - start_time
        )

        result = results[0]

        confidences = []

        for box in result.boxes:

            conf = float(box.conf[0])

            confidences.append(conf)

        avg_conf = (
            np.mean(confidences)*100
            if confidences
            else 0
        )

        st.session_state.total_tested += 1

        st.session_state.avg_confidence.append(
            avg_conf
        )

        st.session_state.inference_times.append(
            inference_time
        )

        with col2:

            st.subheader("Detection Result")

            st.image(
                result.plot(),
                use_container_width=True
            )

        st.write("")

        st.markdown(f"""
        <div class="card">
        <h3>🎯 Confidence Score</h3>
        <h2>{avg_conf:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)

        detected_classes = []

        for box in result.boxes:

            class_id = int(box.cls[0])

            detected_classes.append(
                model.names[class_id]
            )

        if len(detected_classes) > 0:

            df = pd.DataFrame({
                "Detected Object": detected_classes
            })

            st.subheader("Detected Objects")

            st.dataframe(
                df,
                use_container_width=True
            )

        else:

            st.warning(
                "No object detected."
            )

# =====================================================
# STATISTICS PAGE
# =====================================================

elif menu == "📊 Statistics":

    st.title("📊 Statistics Dashboard")

    total_data = st.session_state.total_tested

    if len(st.session_state.avg_confidence) > 0:

        avg_accuracy = np.mean(
            st.session_state.avg_confidence
        )

    else:

        avg_accuracy = 0

    if len(st.session_state.inference_times) > 0:

        avg_time = np.mean(
            st.session_state.inference_times
        )

    else:

        avg_time = 0

    col1,col2,col3 = st.columns(3)

    with col1:

        st.markdown(f"""
        <div class="metric-card">
        <h3>📂 Tested Data</h3>
        <h1>{total_data}</h1>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown(f"""
        <div class="metric-card">
        <h3>🎯 Model Accuracy</h3>
        <h1>{avg_accuracy:.2f}%</h1>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown(f"""
        <div class="metric-card">
        <h3>⚡ Inference Time</h3>
        <h1>{avg_time:.3f}s</h1>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    chart_data = pd.DataFrame({
        "Metric":[
            "Tested Data",
            "Accuracy",
            "Inference Time"
        ],
        "Value":[
            total_data,
            avg_accuracy,
            avg_time
        ]
    })

    st.subheader("Performance Overview")

    st.bar_chart(
        chart_data.set_index("Metric")
    )

    st.success(
        "Statistics generated from prediction history."
    )