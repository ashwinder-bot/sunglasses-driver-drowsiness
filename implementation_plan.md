# AI-Powered Driver Drowsiness Detection System — Implementation Plan

## Dataset Analysis Summary

The **NTHU Drowsy Driver Detection Dataset** is a **video-based** dataset with frame-level annotations:

| Split | Subjects | Videos Available | Annotation Files |
|-------|----------|-----------------|-----------------|
| Training | 18 (001–036) | 47 `.avi` files (sparse) | 1,012 `.txt` files |
| Evaluation | 4 (004, 022, 026, 030) | 20 `.mp4` files (complete) | Full annotations per video |
| Testing | 14 (003–037) | 70 `.mp4` files (complete) | Drowsiness labels per scenario |

**Scenarios per subject:** `noglasses`, `glasses`, `nightglasses`, `night_noglasses`, `sunglasses`

**Annotation format:** One long string of digits — each character = one frame's label:
- `_drowsiness.txt`: `0` = Alert, `1` = Drowsy
- `_head.txt`: `0` = Still, `1` = Nodding, `2` = Looking aside
- `_mouth.txt`: `0` = Still, `1` = Yawning, `2` = Talking/Laughing
- `_eye.txt`: `0` = Still, `1` = Sleepy-eyes

**Video specs:** 640×480, 30fps (day) / 15fps (night), AVI/MP4

---

## 🕶️ Core Innovation: Sunglasses-Robust Detection

> [!IMPORTANT]
> ### The Problem
> Traditional drowsiness detection relies on **eye features** (Eye Aspect Ratio, blink rate, PERCLOS).
> When sunglasses are worn, **eyes are completely hidden** → these methods **100% fail**.

### Our Solution: Multi-Modal Detection System

We use **THREE parallel detection channels** that work even when eyes are invisible:

```mermaid
graph TD
    subgraph INPUT["📹 Video Frame"]
        A["Driver Frame<br/>(may wear sunglasses)"]
    end

    subgraph CHANNEL1["Channel 1: Yawning Detection 👄"]
        B["MediaPipe Face Mesh<br/>(468 landmarks)"]
        C["Extract Mouth Landmarks<br/>(points 13, 14, 78, 308, 82, 312, 87, 317)"]
        D["Calculate MAR<br/>(Mouth Aspect Ratio)"]
        E{"MAR > 0.6?"}
        F["🟡 YAWNING DETECTED"]
    end

    subgraph CHANNEL2["Channel 2: Head Nodding Detection 🔽"]
        G["MediaPipe Face Mesh<br/>(Pose Estimation)"]
        H["Calculate Head Angles<br/>(Pitch, Yaw, Roll)"]
        I{"Pitch > 15°<br/>for >1 sec?"}
        J["🟡 HEAD NOD DETECTED"]
    end

    subgraph CHANNEL3["Channel 3: CNN Visual Pattern 🧠"]
        K["Resize to 224×224"]
        L["MobileNetV2 CNN<br/>(trained on ALL scenarios<br/>including sunglasses)"]
        M["Drowsy Probability"]
    end

    subgraph FUSION["🔀 Decision Fusion"]
        N["Weighted Combination:<br/>CNN Score × 0.4<br/>+ Yawn Score × 0.35<br/>+ Head Nod Score × 0.25"]
        O{"Combined > threshold<br/>for N frames?"}
        P["🔴 DROWSY ALERT!"]
        Q["🟢 ALERT / AWAKE"]
    end

    A --> B --> C --> D --> E
    E -->|Yes| F --> N
    A --> G --> H --> I
    I -->|Yes| J --> N
    A --> K --> L --> M --> N
    N --> O
    O -->|Yes| P
    O -->|No| Q

    style INPUT fill:#0d1117,stroke:#58a6ff,color:#fff
    style CHANNEL1 fill:#161b22,stroke:#f0883e,color:#fff
    style CHANNEL2 fill:#161b22,stroke:#a371f7,color:#fff
    style CHANNEL3 fill:#161b22,stroke:#3fb950,color:#fff
    style FUSION fill:#161b22,stroke:#f85149,color:#fff
```

### Channel 1: Yawning Detection (Works 100% with sunglasses ✅)

**How it works:** MediaPipe Face Mesh gives us 468 facial landmarks. The **mouth landmarks** are fully visible even with sunglasses.

```
Mouth Aspect Ratio (MAR) = (vertical distances) / (horizontal distance)

        Upper lip (13)
           |
Left(78) ---- Right(308)    ← Horizontal reference
           |
        Lower lip (14)

Normal talking: MAR ≈ 0.3-0.4
Yawning:        MAR ≈ 0.6-1.0+ (mouth opens WIDE)
```

- Track yawning frequency over a sliding window (e.g., 60 seconds)
- **3+ yawns in 60 seconds** = strong drowsiness signal
- Each yawn event contributes to the drowsiness score

### Channel 2: Head Nodding Detection (Works 100% with sunglasses ✅)

**How it works:** Using face mesh landmarks, we estimate 3D head pose angles:

```
Head Pose Angles:
┌─────────┬──────────────────────────────────────┐
│ Pitch   │ Head tilts forward/backward (nodding)│
│ Yaw     │ Head turns left/right                │
│ Roll    │ Head tilts sideways                  │
└─────────┴──────────────────────────────────────┘

Normal driving:  Pitch ≈ 0° to -10°
Drowsy nodding:  Pitch > 15° (head drops forward)
                 Then snaps back — repeated pattern
```

- Detect **sudden pitch changes** > 15° that last > 0.5 seconds
- Count nodding frequency over time
- Track if head stays in drooped position (falling asleep)

### Channel 3: CNN Visual Learning (Trained on sunglasses data ✅)

**How it works:** The NTHU dataset already includes **sunglasses scenario videos** with drowsiness labels. The CNN learns:
- Lower face muscle relaxation patterns
- Jaw position changes
- Overall facial slouching
- Skin tone changes (flushing from fatigue)
- Head position in frame

**Why this works:** The CNN never "learns to look at eyes" for sunglasses frames — it's forced to find alternative visual patterns. By training on all 5 scenarios together, the model learns **scenario-invariant drowsiness features**.

### Decision Fusion: Combining All Three Channels

```python
# Weighted drowsiness score
final_score = (
    cnn_score      * 0.40 +   # CNN visual probability
    yawn_score     * 0.35 +   # Yawning detection signal
    head_nod_score * 0.25     # Head nodding signal
)

# Temporal smoothing: alert only after persistent drowsiness
if final_score > THRESHOLD for N consecutive frames:
    TRIGGER DROWSY ALERT
```

> [!TIP]
> **Why weighted fusion?** During sunglasses scenarios, the CNN might be slightly less confident (no eye features), but yawning and head nodding channels compensate — the system remains robust. The weights can be tuned per-scenario automatically.

---

## Architecture Overview

```mermaid
graph TD
    A["📹 Video Dataset<br/>(NTHU 137 videos)"] --> B["🔧 Frame Extractor<br/>(OpenCV + Annotations)"]
    B --> C["🖼️ Frame Preprocessing<br/>(224×224, normalize)"]
    C --> D["📁 Organized Dataset<br/>(drowsy / non_drowsy)"]
    D --> E["🧠 CNN Model<br/>(MobileNetV2 Transfer Learning)"]
    E --> F["📊 Training & Evaluation<br/>(Metrics, Graphs)"]
    F --> G["💾 Saved Model<br/>(.h5)"]
    G --> H["🔀 Multi-Modal Detector<br/>(CNN + MAR + Head Pose)"]
    H --> I["🌐 Flask Web Dashboard<br/>(Real-time Detection)"]

    style A fill:#1a1a2e,stroke:#e94560,color:#fff
    style E fill:#1a1a2e,stroke:#0f3460,color:#fff
    style H fill:#1a1a2e,stroke:#f0883e,color:#fff
    style I fill:#1a1a2e,stroke:#16213e,color:#fff
```

---

## Proposed Changes

### Phase 1: Environment Setup

#### [NEW] [requirements.txt](file:///e:/sunglasses/requirements.txt)
```
tensorflow
opencv-python
mediapipe
matplotlib
seaborn
tqdm
flask
scikit-learn
numpy
pandas
pillow
```

---

### Phase 2: Data Processing Pipeline

#### [NEW] [src/config.py](file:///e:/sunglasses/src/config.py)
Central configuration:
- Paths to dataset, output directories
- Image size: 224×224
- Frame sampling rate: every 5th frame
- MAR threshold: 0.6
- Head pitch threshold: 15°
- Drowsiness score weights
- Temporal window sizes

#### [NEW] [src/data_extractor.py](file:///e:/sunglasses/src/data_extractor.py)
- Scan all available videos across Training (47), Evaluation (20), Testing (70) datasets
- For each video: find matching `_drowsiness.txt` annotation
- Extract frames, sample every 5th frame
- Label: `0` → save to `extracted_frames/non_drowsy/`, `1` → save to `extracted_frames/drowsy/`
- Also extract `_mouth.txt` and `_head.txt` annotations to create multi-label features for enhanced training
- Track scenario metadata (sunglasses/glasses/night/etc.) for per-scenario evaluation
- Handle class imbalance via undersampling or class weights

#### [NEW] [src/data_loader.py](file:///e:/sunglasses/src/data_loader.py)
- `ImageDataGenerator` with augmentation: rotation (±15°), horizontal flip, brightness shifts (±20%), zoom (±10%)
- Train/validation split: 80/20
- Normalize pixel values to [0, 1]
- Return train and validation generators

---

### Phase 3: Model Development

#### [NEW] [src/model.py](file:///e:/sunglasses/src/model.py)
**CNN Model (MobileNetV2 Transfer Learning):**
- Base: MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
- Freeze base layers initially
- Add: GlobalAveragePooling2D → Dense(256, ReLU) → Dropout(0.5) → Dense(128, ReLU) → Dropout(0.3) → Dense(1, Sigmoid)
- Fine-tune last 30 layers after initial training

#### [NEW] [src/feature_extractor.py](file:///e:/sunglasses/src/feature_extractor.py)
**Geometric Feature Extraction (MediaPipe-based):**

**Yawning Detection:**
- Initialize MediaPipe Face Mesh with `max_num_faces=1`
- Extract mouth landmarks (inner lip: 13, 14, 78, 308; outer: 82, 312, 87, 317)
- Calculate MAR = sum(vertical_distances) / (2 × horizontal_distance)
- Return yawning probability: 0.0 (mouth closed) to 1.0 (wide yawn)
- Track yawn count over sliding window

**Head Pose Estimation:**
- Use face mesh landmarks (nose tip, chin, left/right eye corners, mouth corners)
- Solve PnP (Perspective-n-Point) to get rotation vector
- Convert to Euler angles (pitch, yaw, roll)
- Detect nodding: pitch exceeds threshold, then returns
- Return head_nod probability: 0.0 (upright) to 1.0 (severe nod)

**Combined output per frame:**
```python
{
    "mar": 0.72,            # Mouth Aspect Ratio
    "is_yawning": True,     # MAR > threshold
    "yawn_count_60s": 3,    # Yawns in last 60 seconds
    "head_pitch": 22.5,     # Degrees
    "head_roll": 3.1,       # Degrees
    "is_nodding": True,     # Pitch > threshold
    "nod_count_60s": 5,     # Nods in last 60 seconds
    "yawn_score": 0.85,     # Normalized yawn drowsiness signal
    "head_score": 0.70,     # Normalized head drowsiness signal
}
```

---

### Phase 4: Training Pipeline

#### [NEW] [src/train.py](file:///e:/sunglasses/src/train.py)
- Load training data via generators
- Compile: Adam(lr=0.001), binary_crossentropy, metrics=['accuracy']
- Callbacks: EarlyStopping(patience=5), ReduceLROnPlateau(patience=3), ModelCheckpoint
- Phase 1: Train with frozen base (10 epochs)
- Phase 2: Unfreeze last 30 layers, lower lr to 0.0001, train 10 more epochs
- Save model to `models/drowsiness_cnn.h5`
- Save training history as JSON

#### [NEW] [src/evaluate.py](file:///e:/sunglasses/src/evaluate.py)
- Generate accuracy/loss curves
- Confusion matrix heatmap
- Classification report (precision, recall, F1)
- **Per-scenario breakdown**: Show performance on sunglasses vs noglasses vs night scenarios
- ROC curve and AUC score
- Save all plots to `outputs/`

---

### Phase 5: Multi-Modal Detector (The Sunglasses-Robust Engine)

#### [NEW] [src/detector.py](file:///e:/sunglasses/src/detector.py)
The **core detection engine** combining all three channels:

```python
class DrowsinessDetector:
    def __init__(self):
        self.cnn_model = load_model('models/drowsiness_cnn.h5')
        self.feature_extractor = FeatureExtractor()  # MediaPipe-based
        self.yawn_history = deque(maxlen=1800)  # 60s at 30fps
        self.head_history = deque(maxlen=1800)
        self.drowsy_frame_count = 0
        self.alert_threshold = 10  # consecutive frames

    def process_frame(self, frame):
        # Channel 1: CNN prediction
        cnn_score = self.cnn_model.predict(preprocess(frame))

        # Channel 2: Yawning detection (works with sunglasses!)
        features = self.feature_extractor.extract(frame)
        yawn_score = features['yawn_score']

        # Channel 3: Head nodding (works with sunglasses!)
        head_score = features['head_score']

        # Fusion
        final_score = (cnn_score * 0.4) + (yawn_score * 0.35) + (head_score * 0.25)

        # Temporal smoothing
        if final_score > 0.5:
            self.drowsy_frame_count += 1
        else:
            self.drowsy_frame_count = max(0, self.drowsy_frame_count - 1)

        is_drowsy = self.drowsy_frame_count >= self.alert_threshold

        return {
            'is_drowsy': is_drowsy,
            'score': final_score,
            'cnn_score': cnn_score,
            'yawn_score': yawn_score,
            'head_score': head_score,
            'mar': features['mar'],
            'head_pitch': features['head_pitch'],
            'is_yawning': features['is_yawning'],
            'is_nodding': features['is_nodding'],
        }
```

**Why this works for sunglasses:**
- Even if CNN confidence drops slightly (no eye info), yawning and head nodding channels provide strong signals
- Weighted fusion ensures the system doesn't rely on any single channel
- Temporal smoothing prevents false alarms from momentary detections

---

### Phase 6: Web Dashboard (Flask)

#### [NEW] [app.py](file:///e:/sunglasses/app.py)
Flask application:
- `/` — Dashboard page
- `/video_feed` — MJPEG live stream with detection overlays
- `/api/status` — Real-time JSON: `{is_drowsy, score, mar, head_pitch, ...}`
- `/api/metrics` — Model performance metrics and training history
- `/upload` — Upload video for analysis
- `/api/detection_mode` — Switch between video file / webcam

#### [NEW] [templates/index.html](file:///e:/sunglasses/templates/index.html)
Premium dark dashboard showing:
- **Live Video Feed** with face detection overlay, MAR value, head angle
- **Detection Status** — Large animated badge (🟢 ALERT / 🔴 DROWSY)
- **Feature Gauges** — Real-time MAR, Head Pitch, CNN confidence meters
- **Channel Breakdown** — Which channels are triggering (Mouth? Head? CNN?)
- **Performance Graphs** — Training accuracy/loss (Chart.js)
- **Confusion Matrix** — Interactive heatmap
- **Alert Timeline** — History of drowsiness events with timestamps

#### [NEW] [static/css/style.css](file:///e:/sunglasses/static/css/style.css)
Dark glassmorphism design with animated indicators

#### [NEW] [static/js/app.js](file:///e:/sunglasses/static/js/app.js)
Real-time polling, Chart.js visualizations, alert sound

---

### Phase 7: Orchestration

#### [NEW] [run_pipeline.py](file:///e:/sunglasses/run_pipeline.py)
Master script: extract → train → evaluate → launch dashboard

---

## Project Structure

```
e:\sunglasses\
├── app.py                          # Flask web application
├── run_pipeline.py                 # Master pipeline script
├── requirements.txt                # Dependencies
├── src/
│   ├── config.py                   # Configuration
│   ├── data_extractor.py           # Frame extraction from videos
│   ├── data_loader.py              # Data loading & augmentation
│   ├── model.py                    # CNN model definition
│   ├── feature_extractor.py        # 🕶️ MediaPipe MAR + Head Pose
│   ├── train.py                    # Training script
│   ├── evaluate.py                 # Evaluation & metrics
│   └── detector.py                 # 🔀 Multi-modal detection engine
├── templates/
│   └── index.html                  # Dashboard UI
├── static/
│   ├── css/style.css               # Styles
│   └── js/app.js                   # Frontend logic
├── models/                         # Saved trained models
├── outputs/                        # Evaluation plots & reports
├── extracted_frames/               # Extracted & labeled frames
│   ├── drowsy/
│   └── non_drowsy/
└── Drowsiness Dataset/             # Original NTHU dataset (existing)
```

---

## User Review Required

> [!WARNING]
> **Training Data Limitation**: Only 47 of ~360 training videos exist. Plan uses all available videos (137 total) + transfer learning to compensate. Should yield ~50,000+ labeled frames after sampling.

> [!IMPORTANT]
> **GPU**: TensorFlow training on CPU will be slow (~1-2 hours). GPU with CUDA will be much faster (~10-20 min).

---

## Verification Plan

### Automated Tests
1. Run frame extraction — verify output counts match annotations
2. Train model — target >80% validation accuracy
3. Generate all evaluation plots and metrics
4. Test multi-modal detector on sunglasses scenario videos → verify yawning and head nodding detection triggers correctly even without eye visibility
5. Launch Flask app — verify all endpoints

### Manual Verification
1. Visual inspection: extracted frames correctly labeled
2. Training curves: check for overfitting/underfitting
3. **Sunglasses test**: Run detection on sunglasses videos — confirm MAR and head pose channels compensate for missing eye features
4. Dashboard: test real-time video feed, status indicators, and alert system
