"""
Multi-Modal Drowsiness Detector: Combines CNN + Yawning (MAR) + Head Pose
for robust detection even with sunglasses.
"""
import cv2
import numpy as np
import time
from collections import deque

import tensorflow as tf
from src.config import (
    MODEL_PATH, IMG_SIZE, DEFAULT_FPS,
    WEIGHT_CNN, WEIGHT_YAWN, WEIGHT_HEAD,
    DROWSY_THRESHOLD, ALERT_CONSECUTIVE_FRAMES,
    MAR_THRESHOLD, HEAD_PITCH_THRESHOLD
)
from src.feature_extractor import FeatureExtractor


class DrowsinessDetector:
    """
    Multi-modal drowsiness detection engine.

    Combines three detection channels:
    1. CNN (MobileNetV2) — visual pattern recognition
    2. Yawning Detection — Mouth Aspect Ratio via MediaPipe
    3. Head Nodding — 3D head pose estimation

    All three channels work even when the driver wears sunglasses.
    """

    def __init__(self, model_path=None):
        self.model_path = model_path or MODEL_PATH
        self.model = None
        self.feature_extractor = FeatureExtractor(fps=DEFAULT_FPS)

        # State tracking
        self.drowsy_frame_count = 0
        self.is_drowsy = False
        self.alert_history = deque(maxlen=1000)
        self.frame_count = 0
        self.start_time = time.time()

        # Score history for smoothing
        self.score_history = deque(maxlen=30)

        # Load model
        self._load_model()

    def _load_model(self):
        """Load the trained CNN model."""
        try:
            import os
            if os.path.exists(self.model_path):
                self.model = tf.keras.models.load_model(self.model_path)
                print(f"  [Detector] CNN model loaded from {self.model_path}")
            else:
                print(f"  [Detector] No model found at {self.model_path}")
                print(f"  [Detector] Running in feature-only mode (MAR + Head Pose)")
        except Exception as e:
            print(f"  [Detector] Error loading model: {e}")
            print(f"  [Detector] Running in feature-only mode (MAR + Head Pose)")

    def _preprocess_frame(self, frame):
        """Preprocess frame for CNN inference."""
        img = cv2.resize(frame, IMG_SIZE)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        return img

    def _get_cnn_score(self, frame):
        """Get drowsiness probability from CNN."""
        if self.model is None:
            return 0.5  # Neutral if no model

        preprocessed = self._preprocess_frame(frame)
        prediction = self.model.predict(preprocessed, verbose=0)
        return float(prediction[0][0])

    def process_frame(self, frame):
        """
        Process a single frame through all three detection channels.

        Args:
            frame: BGR image (numpy array)

        Returns:
            dict with detection results:
            - is_drowsy: bool (final verdict)
            - final_score: float (0-1, combined score)
            - cnn_score: float (CNN channel)
            - yawn_score: float (yawning channel)
            - head_score: float (head nodding channel)
            - features: dict (all geometric features)
            - drowsy_frames: int (consecutive drowsy frame count)
        """
        self.frame_count += 1

        # --- Channel 1: CNN Visual Score ---
        cnn_score = self._get_cnn_score(frame)

        # --- Channels 2 & 3: Geometric Features (MAR + Head Pose) ---
        features = self.feature_extractor.extract(frame)
        yawn_score = features["yawn_score"]
        head_score = features["head_score"]

        # --- Weighted Fusion ---
        if self.model is not None:
            final_score = (
                cnn_score * WEIGHT_CNN +
                yawn_score * WEIGHT_YAWN +
                head_score * WEIGHT_HEAD
            )
        else:
            # If no CNN model, rely more on geometric features
            final_score = (
                yawn_score * 0.55 +
                head_score * 0.45
            )

        # Smooth the score
        self.score_history.append(final_score)
        smoothed_score = np.mean(self.score_history)

        # --- Temporal Decision ---
        if smoothed_score > DROWSY_THRESHOLD:
            self.drowsy_frame_count += 1
        else:
            self.drowsy_frame_count = max(0, self.drowsy_frame_count - 2)

        self.is_drowsy = self.drowsy_frame_count >= ALERT_CONSECUTIVE_FRAMES

        # Track alert events
        if self.is_drowsy:
            self.alert_history.append({
                "time": time.time() - self.start_time,
                "score": smoothed_score,
                "yawn": features["is_yawning"],
                "nod": features["is_nodding"]
            })

        return {
            "is_drowsy": self.is_drowsy,
            "final_score": round(smoothed_score, 3),
            "cnn_score": round(cnn_score, 3),
            "yawn_score": round(yawn_score, 3),
            "head_score": round(head_score, 3),
            "features": features,
            "drowsy_frames": self.drowsy_frame_count,
            "frame_count": self.frame_count
        }

    def annotate_frame(self, frame, result):
        """
        Draw detection results on the frame for visualization.
        """
        h, w = frame.shape[:2]

        # --- Status banner (top) ---
        if result["is_drowsy"]:
            # Red banner for DROWSY
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 180), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            cv2.putText(frame, "DROWSY - WAKE UP!", (w // 2 - 180, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        else:
            # Green banner for ALERT
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 80), (0, 130, 0), -1)
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
            cv2.putText(frame, "ALERT", (w // 2 - 50, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

        # --- Feature details (draw on frame) ---
        self.feature_extractor.draw_features(frame, result["features"])

        # --- Score display (bottom-right) ---
        score_text = f"Score: {result['final_score']:.2f}"
        cv2.putText(frame, score_text, (w - 220, h - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Channel breakdown
        cv2.putText(frame, f"CNN:{result['cnn_score']:.2f} Y:{result['yawn_score']:.2f} H:{result['head_score']:.2f}",
                    (w - 320, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        return frame

    def process_video(self, video_path, output_path=None, display=False):
        """
        Process an entire video file and return detection results.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video: {video_path}")
            return []

        fps = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS

        # Video writer if output path specified
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, actual_fps, (width, height))

        results = []
        self.reset()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            result = self.process_frame(frame)
            results.append(result)

            annotated = self.annotate_frame(frame.copy(), result)

            if writer:
                writer.write(annotated)

            if display:
                cv2.imshow("Drowsiness Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()

        return results

    def reset(self):
        """Reset detector state for a new video."""
        self.drowsy_frame_count = 0
        self.is_drowsy = False
        self.alert_history.clear()
        self.frame_count = 0
        self.start_time = time.time()
        self.score_history.clear()
        self.feature_extractor.reset()

    def get_status(self):
        """Get current detector status for the API."""
        elapsed = time.time() - self.start_time
        return {
            "is_drowsy": self.is_drowsy,
            "drowsy_frames": self.drowsy_frame_count,
            "total_frames": self.frame_count,
            "elapsed_time": round(elapsed, 1),
            "alert_count": len(self.alert_history),
            "recent_alerts": list(self.alert_history)[-5:]
        }
