"""
Flask Web Application: Dashboard for the Driver Drowsiness Detection System.
"""
import os
import sys
import json
import time
import threading
import cv2
import numpy as np

from flask import Flask, render_template, Response, jsonify, request

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    MODEL_PATH, OUTPUTS_DIR, HISTORY_PATH,
    TESTING_DIR, EVALUATION_DIR
)
from src.detector import DrowsinessDetector

app = Flask(__name__)

# Global detector instance
detector = None
video_capture = None
current_result = {}
video_source = None
video_lock = threading.Lock()


def get_detector():
    """Lazy-load the detector."""
    global detector
    if detector is None:
        detector = DrowsinessDetector()
    return detector


def generate_frames():
    """Generator that yields MJPEG frames for video streaming."""
    global video_capture, current_result

    det = get_detector()

    while True:
        if video_capture is None or not video_capture.isOpened():
            # Generate a placeholder frame
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "No video source", (180, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 100, 100), 2)
            _, buffer = cv2.imencode(".jpg", frame)
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
            time.sleep(0.1)
            continue

        with video_lock:
            ret, frame = video_capture.read()

        if not ret:
            # Loop the video
            if video_capture is not None:
                video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        # Run detection
        result = det.process_frame(frame)
        current_result = result

        # Annotate frame
        annotated = det.annotate_frame(frame.copy(), result)

        # Encode as JPEG
        _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

        # Control frame rate
        time.sleep(0.033)  # ~30fps


@app.route("/")
def index():
    """Main dashboard page."""
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """MJPEG video stream endpoint."""
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    """Get current detection status."""
    det = get_detector()
    status = det.get_status()

    # Add current result info, ensuring NO numpy floats are sent directly to jsonify
    if current_result:
        features = current_result.get("features", {})
        status.update({
            "final_score": float(current_result.get("final_score", 0.0)),
            "cnn_score": float(current_result.get("cnn_score", 0.0)),
            "yawn_score": float(current_result.get("yawn_score", 0.0)),
            "head_score": float(current_result.get("head_score", 0.0)),
            "mar": float(features.get("mar", 0.0)),
            "head_pitch": float(features.get("head_pitch", 0.0)),
            "is_yawning": bool(features.get("is_yawning", False)),
            "is_nodding": bool(features.get("is_nodding", False)),
        })

    return jsonify(status)


@app.route("/api/metrics")
def api_metrics():
    """Get model performance metrics."""
    metrics = {}

    # Training history
    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH, "r") as f:
            metrics["history"] = json.load(f)

    # Classification report
    report_path = os.path.join(OUTPUTS_DIR, "classification_report.json")
    if os.path.exists(report_path):
        with open(report_path, "r") as f:
            metrics["report"] = json.load(f)

    # Extraction stats
    stats_path = os.path.join(OUTPUTS_DIR, "extraction_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path, "r") as f:
            metrics["dataset"] = json.load(f)

    # Model info
    metrics["model_exists"] = os.path.exists(MODEL_PATH)

    return jsonify(metrics)


@app.route("/api/load_video", methods=["POST"])
def load_video():
    """Load a video source (file path or webcam index)."""
    global video_capture, video_source

    data = request.get_json() or {}
    source = data.get("source", "0")

    # Reset detector
    det = get_detector()
    det.reset()

    with video_lock:
        if video_capture is not None:
            video_capture.release()

        if source == "webcam" or source == "0":
            video_capture = cv2.VideoCapture(0)
            video_source = "webcam"
        else:
            video_capture = cv2.VideoCapture(source)
            video_source = source

    success = video_capture is not None and video_capture.isOpened()
    return jsonify({
        "success": success,
        "source": video_source,
        "message": "Video loaded successfully" if success else "Failed to load video"
    })


@app.route("/api/sample_videos")
def sample_videos():
    """List available sample videos from the dataset."""
    videos = []

    # Check testing dataset
    if os.path.exists(TESTING_DIR):
        for f in sorted(os.listdir(TESTING_DIR)):
            if f.endswith(".mp4"):
                videos.append({
                    "name": f,
                    "path": os.path.join(TESTING_DIR, f),
                    "scenario": _get_scenario(f)
                })

    # Check evaluation dataset
    if os.path.exists(EVALUATION_DIR):
        for subject_dir in sorted(os.listdir(EVALUATION_DIR)):
            subject_path = os.path.join(EVALUATION_DIR, subject_dir)
            if os.path.isdir(subject_path):
                for f in sorted(os.listdir(subject_path)):
                    if f.endswith(".mp4"):
                        videos.append({
                            "name": f,
                            "path": os.path.join(subject_path, f),
                            "scenario": _get_scenario(f)
                        })

    return jsonify(videos)


def _get_scenario(filename):
    """Extract scenario from filename."""
    fn = filename.lower()
    if "sunglasses" in fn:
        return "sunglasses"
    elif "nightglasses" in fn or "night_glasses" in fn:
        return "nightglasses"
    elif "nightnoglasses" in fn or "night_noglasses" in fn:
        return "night_noglasses"
    elif "noglasses" in fn:
        return "noglasses"
    elif "glasses" in fn:
        return "glasses"
    return "unknown"


@app.route("/api/stop_video", methods=["POST"])
def stop_video():
    """Stop the current video source."""
    global video_capture, video_source

    with video_lock:
        if video_capture is not None:
            video_capture.release()
            video_capture = None
    video_source = None

    return jsonify({"success": True, "message": "Video stopped"})


if __name__ == "__main__":
    print("=" * 60)
    print("  Driver Drowsiness Detection System — Dashboard")
    print("=" * 60)
    print("\n  Open http://localhost:5000 in your browser\n")
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)
