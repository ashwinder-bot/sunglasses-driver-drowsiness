"""
Feature Extractor: MediaPipe-based geometric feature extraction.
Detects yawning (MAR) and head nodding (pose estimation) — works even with sunglasses.

This is the KEY module that enables drowsiness detection when eyes are hidden.
"""
import cv2
import numpy as np
import time
from collections import deque

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("[WARNING] mediapipe not installed. Feature extraction will use fallback mode.")

from src.config import (
    MAR_THRESHOLD, YAWN_CONSEC_FRAMES, YAWN_WINDOW_SECONDS, YAWN_FREQ_THRESHOLD,
    HEAD_PITCH_THRESHOLD, NOD_WINDOW_SECONDS, NOD_FREQ_THRESHOLD,
    DEFAULT_FPS
)


class FeatureExtractor:
    """
    Extracts geometric facial features that work even when the driver wears sunglasses.

    Features extracted:
    1. Mouth Aspect Ratio (MAR) — detects yawning
    2. Head Pose (Pitch, Yaw, Roll) — detects nodding

    Both features are FULLY VISIBLE even with sunglasses, unlike eye-based methods.
    """

    # MediaPipe Face Mesh landmark indices for mouth
    # Inner lip landmarks for MAR calculation
    UPPER_LIP_TOP = [13]       # Top of upper lip
    LOWER_LIP_BOTTOM = [14]    # Bottom of lower lip
    LEFT_MOUTH = [78]          # Left corner of mouth
    RIGHT_MOUTH = [308]        # Right corner of mouth
    # Additional vertical points for more accurate MAR
    UPPER_LIP_INNER = [82, 87]
    LOWER_LIP_INNER = [312, 317]

    # Landmarks for head pose estimation (3D model points)
    # These are robust facial points visible even with sunglasses
    POSE_LANDMARKS = {
        "nose_tip": 1,
        "chin": 199,
        "left_eye_corner": 33,     # Outer corner (visible with sunglasses frame)
        "right_eye_corner": 263,   # Outer corner (visible with sunglasses frame)
        "left_mouth": 61,
        "right_mouth": 291
    }

    # 3D model points for head pose estimation (generic face model)
    MODEL_POINTS_3D = np.array([
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -330.0, -65.0),     # Chin
        (-225.0, 170.0, -135.0),  # Left eye corner
        (225.0, 170.0, -135.0),   # Right eye corner
        (-150.0, -150.0, -125.0), # Left mouth corner
        (150.0, -150.0, -125.0)   # Right mouth corner
    ], dtype=np.float64)

    def __init__(self, fps=DEFAULT_FPS):
        self.fps = fps

        if MEDIAPIPE_AVAILABLE:
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        else:
            self.face_mesh = None

        # Yawning tracking
        self.yawn_frame_counter = 0
        self.yawn_timestamps = deque(maxlen=500)  # Store yawn event timestamps
        self.is_yawning = False

        # Head nodding tracking
        self.head_drop_start = None
        self.nod_timestamps = deque(maxlen=500)
        self.is_nodding = False
        self.pitch_history = deque(maxlen=int(fps * 3))  # 3 seconds of history

        # Camera matrix (approximate, will be updated with actual frame size)
        self.camera_matrix = None
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    def _update_camera_matrix(self, frame_shape):
        """Update camera intrinsic matrix based on frame dimensions."""
        h, w = frame_shape[:2]
        focal_length = w
        center = (w / 2, h / 2)
        self.camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)

    def calculate_mar(self, landmarks, frame_shape):
        """
        Calculate Mouth Aspect Ratio (MAR).

        MAR = (sum of vertical distances) / (2 × horizontal distance)

        A high MAR (> 0.6) indicates the mouth is wide open — likely yawning.
        This works perfectly even with sunglasses since the mouth is always visible.

                    13 (upper lip top)
                   / | \
            82 ─/   |   \─ 87
           /        |        \
        78 ─────────┼─────────── 308  (horizontal)
           \        |        /
            312 ─\  |  /─ 317
                   \ | /
                    14 (lower lip bottom)
        """
        h, w = frame_shape[:2]

        def get_point(idx):
            lm = landmarks[idx]
            return np.array([lm.x * w, lm.y * h])

        # Get key mouth points
        upper = get_point(13)
        lower = get_point(14)
        left = get_point(78)
        right = get_point(308)

        # Additional vertical measurement points
        upper_inner_1 = get_point(82)
        upper_inner_2 = get_point(87)
        lower_inner_1 = get_point(312)
        lower_inner_2 = get_point(317)

        # Vertical distances
        vert_1 = np.linalg.norm(upper - lower)
        vert_2 = np.linalg.norm(upper_inner_1 - lower_inner_1)
        vert_3 = np.linalg.norm(upper_inner_2 - lower_inner_2)

        # Horizontal distance
        horiz = np.linalg.norm(left - right)

        if horiz < 1e-6:
            return 0.0

        # MAR = average vertical / horizontal
        mar = (vert_1 + vert_2 + vert_3) / (3.0 * horiz)
        return mar

    def estimate_head_pose(self, landmarks, frame_shape):
        """
        Estimate 3D head pose using solvePnP.

        Returns (pitch, yaw, roll) in degrees.
        - Pitch > 0: head tilts down (drowsy nodding)
        - Yaw: head turns left/right
        - Roll: head tilts sideways

        Works with sunglasses because it uses nose, chin, and mouth corners
        which are always visible.
        """
        h, w = frame_shape[:2]

        if self.camera_matrix is None:
            self._update_camera_matrix(frame_shape)

        # Extract 2D image points
        image_points = np.array([
            (landmarks[self.POSE_LANDMARKS["nose_tip"]].x * w,
             landmarks[self.POSE_LANDMARKS["nose_tip"]].y * h),
            (landmarks[self.POSE_LANDMARKS["chin"]].x * w,
             landmarks[self.POSE_LANDMARKS["chin"]].y * h),
            (landmarks[self.POSE_LANDMARKS["left_eye_corner"]].x * w,
             landmarks[self.POSE_LANDMARKS["left_eye_corner"]].y * h),
            (landmarks[self.POSE_LANDMARKS["right_eye_corner"]].x * w,
             landmarks[self.POSE_LANDMARKS["right_eye_corner"]].y * h),
            (landmarks[self.POSE_LANDMARKS["left_mouth"]].x * w,
             landmarks[self.POSE_LANDMARKS["left_mouth"]].y * h),
            (landmarks[self.POSE_LANDMARKS["right_mouth"]].x * w,
             landmarks[self.POSE_LANDMARKS["right_mouth"]].y * h),
        ], dtype=np.float64)

        # Solve PnP to get rotation and translation vectors
        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.MODEL_POINTS_3D,
            image_points,
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return 0.0, 0.0, 0.0

        # Convert rotation vector to rotation matrix
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

        # Decompose to Euler angles
        proj_matrix = np.hstack((rotation_matrix, translation_vector))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(
            np.vstack((proj_matrix, [0, 0, 0, 1]))[:3]
        )

        pitch = euler_angles[0][0]  # Up/down nod
        yaw = euler_angles[1][0]    # Left/right turn
        roll = euler_angles[2][0]   # Sideways tilt

        return pitch, yaw, roll

    def _update_yawn_tracking(self, mar, current_time):
        """Track yawning events using MAR over time."""
        if mar > MAR_THRESHOLD:
            self.yawn_frame_counter += 1
            if self.yawn_frame_counter >= YAWN_CONSEC_FRAMES and not self.is_yawning:
                self.is_yawning = True
                self.yawn_timestamps.append(current_time)
        else:
            if self.is_yawning:
                self.is_yawning = False
            self.yawn_frame_counter = max(0, self.yawn_frame_counter - 1)

        # Count yawns in the sliding window
        window_start = current_time - YAWN_WINDOW_SECONDS
        yawns_in_window = sum(1 for t in self.yawn_timestamps if t > window_start)

        # Normalize yawn score: 0.0 to 1.0
        yawn_score = min(1.0, yawns_in_window / max(YAWN_FREQ_THRESHOLD, 1))

        # Boost score if currently yawning
        if self.is_yawning:
            yawn_score = max(yawn_score, min(1.0, mar / MAR_THRESHOLD * 0.8))

        return yawn_score, yawns_in_window

    def _update_head_tracking(self, pitch, current_time):
        """Track head nodding events using pitch angle over time."""
        self.pitch_history.append(pitch)

        # Detect head drop
        if pitch > HEAD_PITCH_THRESHOLD:
            if self.head_drop_start is None:
                self.head_drop_start = current_time
            self.is_nodding = True
        else:
            if self.head_drop_start is not None:
                drop_duration = current_time - self.head_drop_start
                if drop_duration > 0.3:  # Minimum nod duration
                    self.nod_timestamps.append(current_time)
                self.head_drop_start = None
            self.is_nodding = False

        # Count nods in window
        window_start = current_time - NOD_WINDOW_SECONDS
        nods_in_window = sum(1 for t in self.nod_timestamps if t > window_start)

        # Normalize head score
        head_score = min(1.0, nods_in_window / max(NOD_FREQ_THRESHOLD, 1))

        # Boost if currently in a nod
        if self.is_nodding and pitch > HEAD_PITCH_THRESHOLD:
            head_score = max(head_score, min(1.0, pitch / (HEAD_PITCH_THRESHOLD * 2)))

        return head_score, nods_in_window

    def extract(self, frame):
        """
        Extract all features from a single frame.

        Returns a dict with:
        - mar: Mouth Aspect Ratio
        - is_yawning: bool
        - yawn_count: yawns in sliding window
        - yawn_score: normalized yawning drowsiness signal (0.0-1.0)
        - head_pitch/yaw/roll: head pose angles in degrees
        - is_nodding: bool
        - nod_count: nods in sliding window
        - head_score: normalized head drowsiness signal (0.0-1.0)
        - face_detected: whether a face was found
        """
        current_time = time.time()

        result = {
            "mar": 0.0,
            "is_yawning": False,
            "yawn_count": 0,
            "yawn_score": 0.0,
            "head_pitch": 0.0,
            "head_yaw": 0.0,
            "head_roll": 0.0,
            "is_nodding": False,
            "nod_count": 0,
            "head_score": 0.0,
            "face_detected": False
        }

        if not MEDIAPIPE_AVAILABLE or self.face_mesh is None:
            return result

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False

        # Process frame
        results = self.face_mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            return result

        landmarks = results.multi_face_landmarks[0].landmark
        result["face_detected"] = True

        # --- Channel 1: Yawning (MAR) ---
        mar = self.calculate_mar(landmarks, frame.shape)
        result["mar"] = round(mar, 3)
        result["is_yawning"] = mar > MAR_THRESHOLD

        yawn_score, yawn_count = self._update_yawn_tracking(mar, current_time)
        result["yawn_score"] = round(yawn_score, 3)
        result["yawn_count"] = yawn_count

        # --- Channel 2: Head Pose ---
        try:
            pitch, yaw, roll = self.estimate_head_pose(landmarks, frame.shape)
            result["head_pitch"] = round(pitch, 1)
            result["head_yaw"] = round(yaw, 1)
            result["head_roll"] = round(roll, 1)
            result["is_nodding"] = pitch > HEAD_PITCH_THRESHOLD

            head_score, nod_count = self._update_head_tracking(pitch, current_time)
            result["head_score"] = round(head_score, 3)
            result["nod_count"] = nod_count
        except Exception:
            pass  # Head pose estimation can fail in edge cases

        return result

    def draw_features(self, frame, features):
        """
        Draw feature visualization on the frame.
        Shows MAR gauge, head pose angles, and detection status.
        """
        h, w = frame.shape[:2]

        # --- MAR gauge (top-left) ---
        mar = features["mar"]
        mar_color = (0, 255, 0) if mar < MAR_THRESHOLD else (0, 0, 255)
        cv2.putText(frame, f"MAR: {mar:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, mar_color, 2)
        if features["is_yawning"]:
            cv2.putText(frame, "YAWNING!", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # --- Head pose (top-right) ---
        pitch = features["head_pitch"]
        pitch_color = (0, 255, 0) if abs(pitch) < HEAD_PITCH_THRESHOLD else (0, 0, 255)
        cv2.putText(frame, f"Pitch: {pitch:.1f}°", (w - 200, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, pitch_color, 2)
        if features["is_nodding"]:
            cv2.putText(frame, "NODDING!", (w - 200, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # --- Yawn/Nod counts (bottom) ---
        cv2.putText(frame, f"Yawns(60s): {features['yawn_count']}",
                    (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, f"Nods(60s): {features['nod_count']}",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        return frame

    def reset(self):
        """Reset all tracking state."""
        self.yawn_frame_counter = 0
        self.yawn_timestamps.clear()
        self.is_yawning = False
        self.head_drop_start = None
        self.nod_timestamps.clear()
        self.is_nodding = False
        self.pitch_history.clear()
