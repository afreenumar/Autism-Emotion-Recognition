import cv2
import numpy as np
import streamlit as st

# =====================================================================
# 1. PAGE CONFIGURATION & MINIMAL MODERN DESIGN
# =====================================================================
st.set_page_config(
    page_title="Autism Emotion Recognition",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom minimal CSS for clean, modern AI tool styling
st.markdown(
    """
    <style>
    /* Background and clean modern typography */
    .stApp {
        background-color: #FAFAFA;
        color: #0F172A;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }

    /* Minimal Header */
    .app-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 14px 0 18px 0;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 22px;
    }
    .app-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0F172A;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .app-badge {
        font-size: 0.75rem;
        font-weight: 600;
        background-color: #EFF6FF;
        color: #2563EB;
        padding: 4px 10px;
        border-radius: 9999px;
        border: 1px solid #DBEAFE;
    }

    /* Section Heading & Instruction */
    .main-heading {
        font-size: 1.3rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 4px;
    }
    .instruction-text {
        font-size: 0.95rem;
        color: #64748B;
        margin-bottom: 20px;
    }

    /* Metric badge for detection output */
    .metric-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: #F1F5F9;
        color: #0F172A;
        padding: 6px 14px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.90rem;
        margin-top: 14px;
        margin-bottom: 16px;
        border: 1px solid #E2E8F0;
    }

    /* Minimal Footer */
    .app-footer {
        text-align: center;
        padding: 24px 0 12px 0;
        margin-top: 40px;
        border-top: 1px solid #E2E8F0;
        color: #94A3B8;
        font-size: 0.80rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header
st.markdown(
    """
    <div class="app-header">
        <div class="app-title">
            <span>🧠</span> Autism Emotion Recognition
        </div>
        <div class="app-badge">
            AI Vision Dashboard
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Main Section Heading & Short Instruction
st.markdown('<div class="main-heading">Face Detection & Emotion Analysis</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="instruction-text">Capture a photo using your webcam or upload an image to detect faces.</div>',
    unsafe_allow_html=True,
)

# =====================================================================
# 2. FACE DETECTION PROCESSING ENGINE (PRESERVED ORIGINAL LOGIC)
# =====================================================================
def process_and_display(bytes_data):
    file_bytes = np.frombuffer(bytes_data, dtype=np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if frame is None:
        st.error("Unable to decode the provided image. Please try another file.")
        return

    # Keep a copy of original image for side-by-side display
    original_rgb = cv2.cvtColor(frame.copy(), cv2.COLOR_BGR2RGB)

    # Convert image to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Load face detector (Original Haar Cascade)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    # Check if any face was detected
    if len(faces) == 0:
        st.warning("No face detected. Please try again.")
        st.image(original_rgb, caption="Input Image (No Face Detected)", use_container_width=True)
        return

    for x, y, w, h in faces:
        # Draw rectangle around the face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Crop the detected face for your model
        face_roi = frame[y : y + h, x : x + w]

        # -------------------------------------------------------------
        # PUT YOUR EMOTION / AUTISM RECOGNITION PREDICTION MODEL HERE
        # Example: prediction = model.predict(face_roi)
        # -------------------------------------------------------------

    # Convert BGR to RGB so Streamlit displays correct colors
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Display detected count badge
    st.markdown(
        f"""
        <div class="metric-badge">
            <span>✅</span> Faces Detected: <strong>{len(faces)}</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Display Original and Processed Images side-by-side
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.image(original_rgb, caption="Original Input Image", use_container_width=True)
    with col2:
        st.image(frame_rgb, caption="Processed Image with Detected Faces", use_container_width=True)

# =====================================================================
# 3. DUAL INPUT WORKSPACE: TABS FOR WEBCAM AND FILE UPLOAD
# =====================================================================
tab_webcam, tab_upload = st.tabs(["📷 Use Webcam", "📁 Upload Image"])

with tab_webcam:
    picture = st.camera_input("Take a photo")
    if picture is not None:
        process_and_display(picture.getvalue())

with tab_upload:
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        help="Select a JPG, JPEG, or PNG image file to run face detection.",
    )
    if uploaded_file is not None:
        process_and_display(uploaded_file.getvalue())

# Minimal footer
st.markdown(
    """
    <div class="app-footer">
        Autism Emotion Recognition • Minimal AI Application Dashboard
    </div>
    """,
    unsafe_allow_html=True,
)
