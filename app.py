import streamlit as st
from PIL import Image
from utils import load_model, process_image

st.set_page_config(
    page_title="Visionary AI",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f1f1f;
        text-align: center;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-top: 5px;
        margin-bottom: 20px;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">👁️ Visionary AI</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Real-time object detection powered by YOLOv8</p>', unsafe_allow_html=True)
st.markdown("---")

st.sidebar.header("⚙️ Settings")
model_size = st.sidebar.selectbox("Select Model Size", ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt"), help="Nano (fastest) to Medium (most accurate).")
confidence = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.4, 0.05)

model = load_model(model_size)

tab1, tab2 = st.tabs(["📷 Image Upload", "💻 Webcam Snapshot"])

with tab1:
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)
        with col2:
            st.subheader("Detection Result")
            with st.spinner("Analyzing image..."):
                annotated_image, df = process_image(image, model, confidence)
            st.image(annotated_image, use_container_width=True)
        if not df.empty:
            st.subheader("📊 Detected Objects")
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No objects detected. Try lowering the confidence threshold.")

with tab2:
    st.info("💡 **Note:** Click the button below to capture a frame from your webcam.")
    camera_image = st.camera_input("Take a picture")
    if camera_image is not None:
        image = Image.open(camera_image)
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Captured Frame")
            st.image(image, use_container_width=True)
        with col2:
            st.subheader("Detection Result")
            with st.spinner("Analyzing frame..."):
                annotated_image, df = process_image(image, model, confidence)
            st.image(annotated_image, use_container_width=True)
        if not df.empty:
            st.subheader("📊 Detected Objects")
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No objects detected in this frame.")

st.markdown("---")
st.markdown("<div style='text-align: center; color: gray; font-size: 0.9rem;'>Built with ❤️ using Streamlit & YOLOv8 | © 2024 Visionary AI</div>", unsafe_allow_html=True)