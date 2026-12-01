import threading

from live_monitor import render_live_monitor
import cv2
import numpy as np
import streamlit as st
import mediapipe as mp
import pandas as pd
import hashlib
import io

from PIL import Image
from emotion_model import predict_emotion

# SQLite database functions
from database import (
    save_analysis,
    get_all_analyses,
    delete_analysis,
    clear_history as clear_database_history
)


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Autism Emotion Recognition",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. SESSION STATE INITIALIZATION
# ============================================================

defaults = {
    "current_result": None,
    "last_processed_hash": None,
    "dark_mode": False,
    "font_size": "Medium",
    "high_contrast": False,
    "reduce_motion": True,
    "navigation": "Home"
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# Initialize live monitoring control.
if "live_processing_event" not in st.session_state:

    st.session_state.live_processing_event = threading.Event()

    st.session_state.live_processing_event.set()
# ============================================================
# 3. CALLBACK FUNCTIONS
# ============================================================

def navigate_to(page_name):
    st.session_state.navigation = page_name


def reset_accessibility():
    st.session_state.font_size = "Medium"
    st.session_state.high_contrast = False
    st.session_state.reduce_motion = True
    st.session_state.dark_mode = False


def clear_history():
    clear_database_history()

    st.session_state.current_result = None
    st.session_state.last_processed_hash = None


# ============================================================
# 4. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown("# 🧠 AER")
    st.caption("Autism Emotion Recognition")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Emotion Analysis",
            "Live Expression Monitoring",
            "Analysis History",
            "Analytics",
            "Accessibility & Appearance"
        ],
        key="navigation",
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### Appearance")

    st.toggle(
        "Dark mode",
        key="dark_mode"
    )

    st.caption("Change the website appearance anytime.")

    st.divider()

    st.markdown(
        """
        <div style="font-size:12px; color:gray;">
            AI-powered facial-expression classification
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 5. THEME AND CUSTOM CSS
# ============================================================

if st.session_state.dark_mode:

    background = "#171827"
    surface = "#23253A"
    text_color = "#F4F1FA"
    muted = "#C0BDD0"
    border = "#41435B"

else:

    background = "#FFFDFE"
    surface = "#FFFFFF"
    text_color = "#353047"
    muted = "#777286"
    border = "#F0EAF3"


font_sizes = {
    "Small": "14px",
    "Medium": "16px",
    "Large": "19px"
}

font_size = font_sizes[st.session_state.font_size]

if st.session_state.high_contrast:

    text_color = (
        "#000000"
        if not st.session_state.dark_mode
        else "#FFFFFF"
    )

    muted = text_color
    border = "#777777"


motion_style = (
    "none"
    if st.session_state.reduce_motion
    else "all 0.25s ease"
)


st.markdown(
    f"""
    <style>

    .stApp {{
        background-color: {background};
        color: {text_color};
        font-size: {font_size};
    }}

    [data-testid="stSidebar"] {{
        background-color: {surface};
        border-right: 1px solid {border};
    }}

    .block-container {{
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1250px;
    }}

    h1, h2, h3, h4, p, label {{
        color: {text_color};
    }}

    .hero-card {{
        background: linear-gradient(
            120deg,
            #EDE4FF,
            #FFE8F0,
            #E1F6EC
        );
        padding: 32px;
        border-radius: 22px;
        margin-bottom: 24px;
        color: #40334F;
    }}

    .hero-card h1 {{
        color: #40334F;
        font-size: 34px;
        margin-bottom: 8px;
    }}

    .hero-card p {{
        color: #665B70;
        font-size: 16px;
    }}

    .soft-card {{
        background-color: {surface};
        border: 1px solid {border};
        border-radius: 18px;
        padding: 22px;
        margin-bottom: 14px;
        transition: {motion_style};
    }}

    .soft-card:hover {{
        border-color: #C6B2F2;
    }}

    .soft-card h3 {{
        margin-top: 0;
    }}

    .pink-card {{
        background-color: #FFF0F5;
        border-radius: 16px;
        padding: 18px;
        color: #70465B;
    }}

    .purple-card {{
        background-color: #F1EBFF;
        border-radius: 16px;
        padding: 18px;
        color: #59477D;
    }}

    .mint-card {{
        background-color: #E9F8F0;
        border-radius: 16px;
        padding: 18px;
        color: #426B56;
    }}

    .yellow-card {{
        background-color: #FFF6DF;
        border-radius: 16px;
        padding: 18px;
        color: #78613C;
    }}

    .soft-card p,
    .pink-card p,
    .purple-card p,
    .mint-card p,
    .yellow-card p {{
        color: inherit;
    }}

    div.stButton > button {{
        border-radius: 12px;
        border: 1px solid #D8C8F4;
        padding: 9px 20px;
        font-weight: 600;
    }}

    div.stButton > button:hover {{
        border-color: #A98BDF;
    }}

    [data-testid="stMetric"] {{
        background-color: {surface};
        border: 1px solid {border};
        padding: 16px;
        border-radius: 16px;
    }}

    .footer {{
        text-align: center;
        color: {muted};
        font-size: 12px;
        padding-top: 30px;
        margin-top: 35px;
        border-top: 1px solid {border};
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 6. HELPER: DISPLAY PAGE TITLE
# ============================================================

def page_heading(title, subtitle):

    st.markdown(f"# {title}")

    st.markdown(
        f"<p style='color:{muted};'>{subtitle}</p>",
        unsafe_allow_html=True
    )


# ============================================================
# 7. FACE DETECTION AND PREDICTION
# ============================================================

def analyze_image(image_bytes):

    file_bytes = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    frame = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if frame is None:
        return None

    height, width = frame.shape[:2]

    original_rgb = cv2.cvtColor(
        frame.copy(),
        cv2.COLOR_BGR2RGB
    )

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    predictions = []

    mp_face_detection = mp.solutions.face_detection

    with mp_face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.6
    ) as face_detector:

        results = face_detector.process(rgb_frame)

    if results.detections:

        for face_number, detection in enumerate(
            results.detections,
            start=1
        ):

            bbox = detection.location_data.relative_bounding_box

            x = int(bbox.xmin * width)
            y = int(bbox.ymin * height)
            w = int(bbox.width * width)
            h = int(bbox.height * height)

            margin_x = int(w * 0.12)
            margin_y = int(h * 0.12)

            x1 = max(0, x - margin_x)
            y1 = max(0, y - margin_y)
            x2 = min(width, x + w + margin_x)
            y2 = min(height, y + h + margin_y)

            face_roi = frame[y1:y2, x1:x2]

            if face_roi.size == 0:
                continue

            face_rgb = cv2.cvtColor(
                face_roi,
                cv2.COLOR_BGR2RGB
            )

            face_pil = Image.fromarray(face_rgb)

            emotion, confidence = predict_emotion(face_pil)

            predictions.append({
                "face_number": face_number,
                "emotion": emotion,
                "confidence": round(float(confidence), 2)
            })

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (90, 190, 130),
                2
            )

            label = f"{emotion} ({confidence:.1f}%)"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 12, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (90, 190, 130),
                2,
                cv2.LINE_AA
            )

    processed_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    return {
        "original": original_rgb,
        "processed": processed_rgb,
        "predictions": predictions
    }


# ============================================================
# 8. SAVE RESULTS TO SQLITE DATABASE
# ============================================================

def save_to_database(predictions, image_hash, input_type):

    # One session ID groups all faces from the same image.
    session_id = image_hash[:16]

    for prediction in predictions:

        save_analysis(
            emotion=prediction["emotion"],
            confidence=prediction["confidence"],
            input_type=input_type,
            session_id=session_id,
            face_index=prediction["face_number"]
        )


# ============================================================
# 9. HOME PAGE
# ============================================================

if page == "Home":

    st.markdown(
        """
        <div class="hero-card">
            <h1>Welcome to AER 🧠</h1>
            <p>
                An AI-powered facial-expression classification
                prototype using computer vision and deep learning.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Explore your dashboard")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            <div class="purple-card">
                <h3>📷 Emotion Analysis</h3>
                <p>
                    Capture a photograph or upload an image
                    to detect faces and classify facial expressions.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.button(
            "Start Analysis",
            use_container_width=True,
            on_click=navigate_to,
            args=("Emotion Analysis",)
        )

    with col2:

        st.markdown(
            """
            <div class="pink-card">
                <h3>📊 Analytics</h3>
                <p>
                    Explore the distribution of facial-expression
                    predictions recorded in your analysis history.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.button(
            "View Analytics",
            use_container_width=True,
            on_click=navigate_to,
            args=("Analytics",)
        )

    st.markdown("---")

    st.subheader("Project overview")

    info1, info2, info3 = st.columns(3)

    with info1:

        st.markdown(
            """
            <div class="soft-card">
                <h3>👁️ Computer Vision</h3>
                <p>MediaPipe face detection.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with info2:

        st.markdown(
            """
            <div class="soft-card">
                <h3>🧠 Deep Learning</h3>
                <p>ResNet18 expression classifier.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with info3:

        st.markdown(
            """
            <div class="soft-card">
                <h3>📈 Analytics</h3>
                <p>Permanent prediction history.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.info(
        "This prototype classifies visible facial expressions. "
        "It does not diagnose autism or determine a person's "
        "internal emotional state."
    )


# ============================================================
# 10. EMOTION ANALYSIS PAGE
# ============================================================

elif page == "Emotion Analysis":

    page_heading(
        "Facial Expression Analysis 📷",
        "Capture a photo or upload an image to begin."
    )

    tab_webcam, tab_upload = st.tabs([
        "📷 Webcam",
        "📁 Upload Image"
    ])

    image_bytes = None
    input_type = None

    with tab_webcam:

        st.markdown(
            """
            <div class="soft-card">
                <h3>Take a photograph</h3>
                <p>
                    Position your face clearly inside the camera frame.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        picture = st.camera_input(
            "Capture a photo",
            key="webcam_input"
        )

        if picture is not None:
            image_bytes = picture.getvalue()
            input_type = "Webcam"

    with tab_upload:

        st.markdown(
            """
            <div class="soft-card">
                <h3>Upload an image</h3>
                <p>Select a JPG, JPEG or PNG image.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"],
            key="upload_input"
        )

        if uploaded_file is not None:
            image_bytes = uploaded_file.getvalue()
            input_type = "Uploaded image"

    if image_bytes is not None:

        image_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()

        if (
            st.session_state.last_processed_hash != image_hash
            or st.session_state.current_result is None
        ):

            with st.spinner(
                "Detecting faces and analysing expressions..."
            ):

                try:
                    result = analyze_image(image_bytes)

                except Exception as error:
                    result = None
                    st.error(f"Analysis failed: {error}")

            if result is None:

                if st.session_state.current_result is None:
                    st.error(
                        "The image could not be processed. "
                        "Please try another image."
                    )

            else:

                st.session_state.current_result = result
                st.session_state.last_processed_hash = image_hash

                if result["predictions"]:

                    save_to_database(
                        result["predictions"],
                        image_hash,
                        input_type
                    )

        result = st.session_state.current_result

        if (
            result is not None
            and st.session_state.last_processed_hash == image_hash
        ):

            st.divider()

            if not result["predictions"]:

                st.warning(
                    "No face was detected. Please try an image "
                    "with a clear, visible face."
                )

            else:

                st.success(
                    f"{len(result['predictions'])} face(s) detected!"
                )

            image_col1, image_col2 = st.columns(2)

            with image_col1:

                st.image(
                    result["original"],
                    caption="Original Image",
                    use_container_width=True
                )

            with image_col2:

                st.image(
                    result["processed"],
                    caption="Face Detection and Predictions",
                    use_container_width=True
                )

            if result["predictions"]:

                st.subheader("Analysis Results")

                for prediction in result["predictions"]:

                    with st.container(border=True):

                        result_col1, result_col2 = st.columns(2)

                        with result_col1:

                            st.markdown(
                                f"### Face {prediction['face_number']}"
                            )

                            st.markdown(
                                f"**{prediction['emotion']}**"
                            )

                        with result_col2:

                            st.metric(
                                "Model confidence",
                                f"{prediction['confidence']:.2f}%"
                            )

                        st.progress(
                            min(
                                max(
                                    prediction["confidence"] / 100,
                                    0.0
                                ),
                                1.0
                            )
                        )

                st.caption(
                    "Model confidence indicates the model's "
                    "prediction score. It is not a clinical measure "
                    "of a person's internal emotional state."
                )

# ============================================================
# 11. LIVE EXPRESSION MONITORING PAGE
# ============================================================

elif page == "Live Expression Monitoring":

    render_live_monitor(
        st.session_state.live_processing_event
    )

# ============================================================
# 11. ANALYSIS HISTORY PAGE
# ============================================================

elif page == "Analysis History":

    page_heading(
        "Analysis History 🕒",
        "Review facial-expression predictions saved permanently."
    )

    # Retrieve records directly from SQLite.
    history = get_all_analyses()

    if history:

        history_df = pd.DataFrame(history)

        # Prepare a user-friendly table.
        display_df = history_df.rename(columns={
            "id": "Record ID",
            "session_id": "Session ID",
            "created_at": "Date and Time",
            "input_type": "Input Type",
            "emotion": "Predicted Expression",
            "confidence": "Model Confidence (%)",
            "face_index": "Face"
        })

        metric1, metric2, metric3 = st.columns(3)

        with metric1:

            st.metric(
                "Total predictions",
                len(history_df)
            )

        with metric2:

            st.metric(
                "Analysis sessions",
                history_df["session_id"].nunique()
            )

        with metric3:

            st.metric(
                "Input types",
                history_df["input_type"].nunique()
            )

        st.divider()

        st.subheader("Saved prediction records")

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        # CSV download
        csv_buffer = io.StringIO()

        display_df.to_csv(
            csv_buffer,
            index=False
        )

        st.download_button(
            "⬇️ Download Analysis History (CSV)",
            data=csv_buffer.getvalue(),
            file_name="aer_analysis_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.divider()

        # Delete an individual record
        st.subheader("Manage saved records")

        record_options = history_df["id"].tolist()

        record_labels = {
            row["id"]: (
                f"Record {row['id']} | "
                f"{row['emotion']} | "
                f"{row['created_at']}"
            )
            for _, row in history_df.iterrows()
        }

        selected_record = st.selectbox(
            "Select a record to delete",
            options=record_options,
            format_func=lambda record_id: record_labels[record_id]
        )

        if st.button(
            "Delete selected record",
            use_container_width=True
        ):

            delete_analysis(selected_record)

            st.success("Selected record deleted successfully.")

            st.rerun()

        st.divider()

        # Delete all records
        with st.expander("Clear all analysis history"):

            st.warning(
                "This will permanently delete all saved prediction "
                "records from the SQLite database."
            )

            confirm_clear = st.checkbox(
                "I understand that this action cannot be undone.",
                key="confirm_clear_history"
            )

            if st.button(
                "🗑️ Clear all history",
                disabled=not confirm_clear,
                use_container_width=True
            ):

                clear_history()

                st.success("All analysis history has been cleared.")

                st.rerun()

    else:

        st.info(
            "No saved analysis history yet. "
            "Complete an image analysis to see records here."
        )


# ============================================================
# 12. ANALYTICS PAGE
# ============================================================

elif page == "Analytics":

    page_heading(
        "Expression Analytics 📊",
        "Explore predictions saved in your database."
    )

    # Retrieve permanent records from SQLite.
    history = get_all_analyses()

    if history:

        history_df = pd.DataFrame(history)

        emotion_order = [
            "Anger",
            "Fear",
            "Joy",
            "Sadness",
            "Surprise",
            "Natural"
        ]

        expression_counts = (
            history_df["emotion"]
            .value_counts()
            .reindex(
                emotion_order,
                fill_value=0
            )
        )

        metric1, metric2, metric3 = st.columns(3)

        with metric1:

            st.metric(
                "Total predictions",
                len(history_df)
            )

        with metric2:

            st.metric(
                "Analysis sessions",
                history_df["session_id"].nunique()
            )

        with metric3:

            st.metric(
                "Expression categories",
                len(emotion_order)
            )

        st.divider()

        st.subheader("Expression distribution")

        chart_df = pd.DataFrame({
            "Number of predictions": expression_counts
        })

        st.bar_chart(
            chart_df,
            use_container_width=True
        )

        st.subheader("Prediction breakdown")

        st.dataframe(
            chart_df,
            use_container_width=True
        )

        # Input type distribution
        st.subheader("Analysis input types")

        input_counts = (
            history_df["input_type"]
            .value_counts()
        )

        st.bar_chart(
            input_counts,
            use_container_width=True
        )

        st.caption(
            "These counts represent model predictions stored in "
            "your database. They are not population-level emotion "
            "statistics or measurements of internal feelings."
        )

    else:

        st.info(
            "Analytics will appear after you save some image analyses."
        )


# ============================================================
# 13. ACCESSIBILITY AND APPEARANCE PAGE
# ============================================================

elif page == "Accessibility & Appearance":

    page_heading(
        "Accessibility & Appearance ⚙️",
        "Adjust the interface to make it more comfortable to use."
    )

    st.subheader("Text settings")

    st.selectbox(
        "Font size",
        ["Small", "Medium", "Large"],
        key="font_size"
    )

    st.checkbox(
        "High contrast text",
        key="high_contrast"
    )

    st.divider()

    st.subheader("Motion settings")

    st.checkbox(
        "Reduce interface animations",
        key="reduce_motion"
    )

    st.divider()

    st.subheader("Appearance")

    st.caption(
        "Use the Dark mode toggle in the sidebar "
        "to switch between light and dark themes."
    )

    st.button(
        "Reset accessibility settings",
        on_click=reset_accessibility
    )

    st.caption(
        "These settings affect the website interface. "
        "They do not change the trained model or its predictions."
    )


# ============================================================
# 14. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        <p>🧠 Autism Emotion Recognition</p>
        <p>AI-powered facial-expression classification prototype</p>
        <p>Built using Python · Streamlit · MediaPipe · ResNet18 · SQLite</p>
    </div>
    """,
    unsafe_allow_html=True
)
