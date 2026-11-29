
import cv2
import mediapipe as mp
import av
import streamlit as st
import threading
import uuid

from PIL import Image
from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase
)

from emotion_model import predict_emotion
from database import save_analysis


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AER - Live Expression Detection",
    page_icon="🧠",
    layout="wide"
)

st.title("Live Expression Detection 🧠")

st.write(
    "Real-time facial-expression classification "
    "using MediaPipe and ResNet18."
)


# =====================================================
# SESSION STATE
# =====================================================

if "processing_event" not in st.session_state:
    st.session_state.processing_event = threading.Event()
    st.session_state.processing_event.set()

if "live_session_id" not in st.session_state:
    st.session_state.live_session_id = uuid.uuid4().hex

if "saved_predictions_count" not in st.session_state:
    st.session_state.saved_predictions_count = 0

processing_event = st.session_state.processing_event


# =====================================================
# MONITORING CONTROLS
# =====================================================

st.subheader("Monitoring Controls")

col1, col2 = st.columns(2)

with col1:

    if processing_event.is_set():

        if st.button(
            "⏸ Pause Monitoring",
            use_container_width=True
        ):
            processing_event.clear()
            st.rerun()

    else:

        if st.button(
            "▶ Resume Monitoring",
            use_container_width=True
        ):
            processing_event.set()
            st.rerun()

with col2:

    if processing_event.is_set():
        st.success("Monitoring is active")
    else:
        st.warning("Monitoring is paused")


# =====================================================
# VIDEO PROCESSOR
# =====================================================

class VideoProcessor(VideoProcessorBase):

    def __init__(self, event):

        self.processing_event = event

        self.face_detector = (
            mp.solutions.face_detection.FaceDetection(
                model_selection=1,
                min_detection_confidence=0.6
            )
        )

        self.frame_count = 0
        self.predictions = []

        self.prediction_interval = 8

        # Protect shared prediction data between threads.
        self.prediction_lock = threading.Lock()

    def get_latest_predictions(self):

        with self.prediction_lock:
            return [
                prediction.copy()
                for prediction in self.predictions
            ]

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        # Pause expression processing.
        if not self.processing_event.is_set():

            cv2.putText(
                image,
                "MONITORING PAUSED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 165, 255),
                2,
                cv2.LINE_AA
            )

            return av.VideoFrame.from_ndarray(
                image,
                format="bgr24"
            )

        self.frame_count += 1

        height, width = image.shape[:2]

        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        results = self.face_detector.process(rgb_image)

        current_faces = []

        if results.detections:

            for face_number, detection in enumerate(
                results.detections,
                start=1
            ):

                bbox = (
                    detection.location_data
                    .relative_bounding_box
                )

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

                if x2 <= x1 or y2 <= y1:
                    continue

                current_faces.append({
                    "face_number": face_number,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                })

        # Clear predictions when no face is detected.
        if not current_faces:

            with self.prediction_lock:
                self.predictions = []

        # Run ResNet18 periodically.
        elif self.frame_count % self.prediction_interval == 0:

            new_predictions = []

            for face in current_faces:

                face_roi = image[
                    face["y1"]:face["y2"],
                    face["x1"]:face["x2"]
                ]

                if face_roi.size == 0:
                    continue

                face_rgb = cv2.cvtColor(
                    face_roi,
                    cv2.COLOR_BGR2RGB
                )

                face_pil = Image.fromarray(face_rgb)

                try:

                    emotion, confidence = predict_emotion(
                        face_pil
                    )

                    new_predictions.append({
                        "face_number": face["face_number"],
                        "emotion": emotion,
                        "confidence": float(confidence)
                    })

                except Exception as error:

                    print(
                        "Emotion prediction error:",
                        error
                    )

            with self.prediction_lock:
                self.predictions = new_predictions

        # Get a safe copy of predictions for display.
        latest_predictions = self.get_latest_predictions()

        prediction_lookup = {
            prediction["face_number"]: prediction
            for prediction in latest_predictions
        }

        # Draw bounding boxes and expression labels.
        for face in current_faces:

            x1 = face["x1"]
            y1 = face["y1"]
            x2 = face["x2"]
            y2 = face["y2"]

            prediction = prediction_lookup.get(
                face["face_number"]
            )

            if prediction:

                label = (
                    f"{prediction['emotion']} "
                    f"({prediction['confidence']:.1f}%)"
                )

            else:
                label = "Analysing..."

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (90, 190, 130),
                2
            )

            cv2.putText(
                image,
                label,
                (x1, max(y1 - 12, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (90, 190, 130),
                2,
                cv2.LINE_AA
            )

        cv2.putText(
            image,
            f"Faces detected: {len(current_faces)}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# =====================================================
# LIVE WEBCAM
# =====================================================

st.subheader("Real-Time Expression Monitoring")

ctx = webrtc_streamer(
    key="aer_live_expression",
    video_processor_factory=lambda: VideoProcessor(
        processing_event
    ),
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)


# =====================================================
# SAVE PREDICTIONS TO DATABASE
# =====================================================

st.divider()

st.subheader("Save Analysis Results")

st.write(
    "Click the button below to save the latest "
    "facial-expression predictions to your analysis history."
)

if st.button(
    "💾 Save Current Predictions",
    use_container_width=True
):

    processor = ctx.video_processor

    if processor is None:

        st.warning(
            "Start the webcam and wait for a prediction first."
        )

    else:

        predictions = processor.get_latest_predictions()

        valid_predictions = [
            prediction
            for prediction in predictions
            if prediction["emotion"] != "Prediction error"
        ]

        if not valid_predictions:

            st.warning(
                "No valid predictions are currently available. "
                "Make sure your face is visible and try again."
            )

        else:

            saved_count = 0

            for prediction in valid_predictions:

                save_analysis(
                    emotion=prediction["emotion"],
                    confidence=prediction["confidence"],
                    input_type="Live Webcam",
                    session_id=st.session_state.live_session_id,
                    face_index=prediction["face_number"]
                )

                saved_count += 1

            st.session_state.saved_predictions_count += saved_count

            st.success(
                f"Successfully saved {saved_count} "
                f"prediction(s) to your database!"
            )


st.metric(
    "Predictions saved during this session",
    st.session_state.saved_predictions_count
)


# =====================================================
# INFORMATION
# =====================================================

st.info(
    "Click Start to begin webcam monitoring. "
    "Use Pause and Resume to control expression processing. "
    "Click Save Current Predictions to store results. "
    "Use Stop to end the webcam stream."
)

st.caption(
    "Predictions represent facial-expression classifications, "
    "not definitive measurements of internal emotional states."
)
