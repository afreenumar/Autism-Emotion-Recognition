
import cv2
import mediapipe as mp
import av
import streamlit as st
import time
import uuid

from PIL import Image
from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase
)

from emotion_model import predict_emotion
from database import save_analysis


# =====================================================
# VIDEO PROCESSOR
# =====================================================

class VideoProcessor(VideoProcessorBase):

    def __init__(self, processing_event):

        self.processing_event = processing_event

        self.face_detector = (
            mp.solutions.face_detection.FaceDetection(
                model_selection=1,
                min_detection_confidence=0.6
            )
        )

        self.frame_count = 0
        self.predictions = []

        # Run the model once every 8 frames.
        self.prediction_interval = 8

        # Save predictions approximately every 5 seconds.
        self.database_save_interval = 5

        self.last_saved_at = {}

        # Unique ID for this monitoring session.
        self.session_id = uuid.uuid4().hex[:12]

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        # -------------------------------------------------
        # PAUSE PROCESSING
        # -------------------------------------------------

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

        # -------------------------------------------------
        # FACE DETECTION
        # -------------------------------------------------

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

        # -------------------------------------------------
        # CLEAR PREDICTIONS WHEN NO FACE IS DETECTED
        # -------------------------------------------------

        if not current_faces:

            self.predictions = []

        # -------------------------------------------------
        # RESNET18 PREDICTION
        # -------------------------------------------------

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

                    confidence = float(confidence)

                    prediction = {
                        "face_number": face["face_number"],
                        "emotion": emotion,
                        "confidence": confidence
                    }

                    new_predictions.append(prediction)

                    # -------------------------------------
                    # SAVE TO SQLITE
                    # -------------------------------------

                    now = time.monotonic()

                    last_saved = self.last_saved_at.get(
                        face["face_number"],
                        0
                    )

                    if (
                        now - last_saved
                        >= self.database_save_interval
                    ):

                        try:

                            save_analysis(
                                emotion=emotion,
                                confidence=confidence,
                                input_type="Live Webcam",
                                session_id=self.session_id,
                                face_index=face["face_number"]
                            )

                            self.last_saved_at[
                                face["face_number"]
                            ] = now

                            print(
                                "Saved live prediction:",
                                emotion,
                                confidence,
                                "Session:",
                                self.session_id
                            )

                        except Exception as database_error:

                            print(
                                "Database saving error:",
                                database_error
                            )

                except Exception as error:

                    print(
                        "Emotion prediction error:",
                        error
                    )

                    new_predictions.append({
                        "face_number": face["face_number"],
                        "emotion": "Prediction error",
                        "confidence": 0.0
                    })

            self.predictions = new_predictions

        # -------------------------------------------------
        # DISPLAY PREDICTIONS
        # -------------------------------------------------

        prediction_lookup = {
            prediction["face_number"]: prediction
            for prediction in self.predictions
        }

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

        # -------------------------------------------------
        # DISPLAY FACE COUNT
        # -------------------------------------------------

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
# LIVE MONITORING PAGE
# =====================================================

def render_live_monitor(processing_event):

    st.markdown("# Live Expression Monitoring 🧠")

    st.markdown(
        "Use your webcam to detect faces and classify "
        "facial expressions in real time."
    )

    st.info(
        "Live predictions are saved to your existing "
        "analysis history approximately once every "
        "5 seconds per detected face."
    )

    # -------------------------------------------------
    # MONITORING CONTROLS
    # -------------------------------------------------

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

            st.success("Expression processing is active")

        else:

            st.warning("Expression processing is paused")

    st.divider()

    # -------------------------------------------------
    # WEBCAM STREAM
    # -------------------------------------------------

    st.subheader("Real-Time Expression Detection")

    webrtc_streamer(
        key="aer_integrated_live_expression",
        video_processor_factory=lambda: VideoProcessor(
            processing_event
        ),
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    st.caption(
        "Click Start to activate your webcam. "
        "Pause stops face detection and expression processing "
        "while the video remains visible. Stop ends the stream."
    )

    st.caption(
        "Predictions are facial-expression classifications, "
        "not definitive measurements of internal emotional states."
    )

    st.divider()

    st.subheader("Where are my live results saved?")

    st.write(
        "Your live webcam predictions are automatically stored "
        "in the same SQLite database used by Image Analysis."
    )

    st.write(
        "Open Analysis History to review, delete or export "
        "your saved prediction records."
    )
