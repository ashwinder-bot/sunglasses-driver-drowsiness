"""
Configuration for the Driver Drowsiness Detection System.
Central place for all paths, hyperparameters, and thresholds.
"""
import os

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "Drowsiness Dataset")
TRAINING_DIR = os.path.join(DATASET_DIR, "Training_Evaluation_Dataset", "Training Dataset")
EVALUATION_DIR = os.path.join(DATASET_DIR, "Training_Evaluation_Dataset", "Evaluation Dataset")
TESTING_DIR = os.path.join(DATASET_DIR, "Testing_Dataset")
TEST_LABELS_DIR = os.path.join(TESTING_DIR, "test_label_txt")

EXTRACTED_FRAMES_DIR = os.path.join(BASE_DIR, "extracted_frames")
DROWSY_DIR = os.path.join(EXTRACTED_FRAMES_DIR, "drowsy")
NON_DROWSY_DIR = os.path.join(EXTRACTED_FRAMES_DIR, "non_drowsy")

MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_PATH = os.path.join(MODELS_DIR, "drowsiness_cnn.h5")
HISTORY_PATH = os.path.join(OUTPUTS_DIR, "training_history.json")

# ─────────────────────────────────────────────
# Image / Data Processing
# ─────────────────────────────────────────────
IMG_SIZE = (224, 224)
FRAME_SAMPLE_RATE = 5          # Extract every Nth frame
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2
MAX_FRAMES_PER_VIDEO = 2000    # Safety cap per video

# ─────────────────────────────────────────────
# Model Hyperparameters
# ─────────────────────────────────────────────
EPOCHS_PHASE1 = 10             # Frozen base training
EPOCHS_PHASE2 = 10             # Fine-tuning
LEARNING_RATE_PHASE1 = 5e-4
LEARNING_RATE_PHASE2 = 1e-4
FINE_TUNE_LAYERS = 30          # Unfreeze last N layers
DROPOUT_1 = 0.4
DROPOUT_2 = 0.5  # Not used anymore, kept for compat
DENSE_1 = 64
DENSE_2 = 32   # Not used anymore, kept for compat

# ─────────────────────────────────────────────
# Yawning Detection (MAR)
# ─────────────────────────────────────────────
MAR_THRESHOLD = 0.45           # Lowered from 0.6 so normal yawns are detected easily
YAWN_CONSEC_FRAMES = 8         # Slightly lowered so short yawns trigger it
YAWN_WINDOW_SECONDS = 60       # Sliding window for yawn frequency
YAWN_FREQ_THRESHOLD = 3        # Yawns in window to indicate drowsiness

# ─────────────────────────────────────────────
# Head Pose Detection
# ─────────────────────────────────────────────
HEAD_PITCH_THRESHOLD = 15.0    # Degrees — head drop threshold
HEAD_NOD_DURATION = 0.5        # Seconds the head must be dropped
NOD_WINDOW_SECONDS = 60        # Sliding window for nod frequency
NOD_FREQ_THRESHOLD = 3         # Nods in window to indicate drowsiness

# ─────────────────────────────────────────────
# Decision Fusion Weights
# ─────────────────────────────────────────────
WEIGHT_CNN = 0.40
WEIGHT_YAWN = 0.35
WEIGHT_HEAD = 0.25
DROWSY_THRESHOLD = 0.5         # Combined score threshold
ALERT_CONSECUTIVE_FRAMES = 10  # Frames of drowsiness before alert

# ─────────────────────────────────────────────
# Video / FPS
# ─────────────────────────────────────────────
DEFAULT_FPS = 30
NIGHT_FPS = 15

# ─────────────────────────────────────────────
# Scenarios
# ─────────────────────────────────────────────
SCENARIOS = ["noglasses", "glasses", "nightglasses", "night_noglasses", "sunglasses"]
VIDEO_TYPES = ["yawning", "slowBlinkWithNodding", "sleepyCombination", "nonsleepyCombination"]

# Create output directories
for d in [EXTRACTED_FRAMES_DIR, DROWSY_DIR, NON_DROWSY_DIR, MODELS_DIR, OUTPUTS_DIR]:
    os.makedirs(d, exist_ok=True)
