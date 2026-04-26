# DrowsiGuard AI: Comprehensive Project & Architecture Report

This document serves as the complete, deep-dive reference for your project. It explains the exact mathematics, machine learning theory, code structure, and pipeline execution workflow.

---

## 1. System Architecture Overview

The system is built on a **Multi-Modal Fusion Architecture**. Instead of relying on a single failure point (like eye-tracking, which fails when wearing sunglasses), the system branches out into three distinct channels.

```mermaid
graph TD
    A[Raw Video Feed / Webcam] --> B(Extract Frame)
    B --> C{Branching Logic}
    
    %% Channel 1
    C -->|Channel 1| D[Preprocess 224x224]
    D --> E((MobileNetV2 CNN))
    E --> F[CNN Score 40%]

    %% Channels 2 & 3
    C -->|Channel 2 & 3| G[MediaPipe Face Mesh]
    
    G --> H[Extract Lip Landmarks 13 & 14]
    H --> I[Calculate MAR Aspect Ratio]
    I --> J[Yawning Score 35%]
    
    G --> K[Extract 6 3D Anchor Points]
    K --> L[SolvePnP Geometric Matrix]
    L --> M[Head Nodding Score 25%]
    
    %% Fusion
    F --> N{Fusion Engine}
    J --> N
    M --> N
    
    N --> O[Temporal Score Smoothing]
    O --> P{Score > 0.5?}
    P -->|Yes| Q((DROWSY ALERT))
    P -->|No| R((ALERT STATUS))
```

---

## 2. Deep Dive: Component by Component

### A. The Data Pipeline (`src/data_loader.py`)
Before the AI can learn, it must be fed data correctly. 
* The system uses `tf.keras.preprocessing.image.ImageDataGenerator`.
* **Flow:** It dynamically loads images from the disk in batches of `32`. 
* **Augmentation:** To prevent memorization, the training generator slightly rotates or shifts the images.
* **Pre-processing:** All images are forcefully resized to $224 \times 224$ pixels and normalized mathematically so color values range between `0.0` and `1.0`.

### B. The Deep Learning CNN (`src/model.py`)
The visual recognition is powered by a Convolutional Neural Network (CNN).
* **The Base:** We use **MobileNetV2** imported from Google. MobileNet is chosen because it uses "depthwise separable convolutions," making it extremely fast for real-time CPU webcam tracking.
* **Transfer Learning:** The base model is pre-trained on millions of images. We freeze its core layers so it serves purely as a feature extractor (finding edges, shadows, facial structures).
* **The Custom Head:** We attach our own "brain" to the top:
  ```python
  x = tf.keras.layers.Dense(64, activation='relu')(x)
  x = tf.keras.layers.Dropout(0.4)(x)
  outputs = tf.keras.layers.Dense(1, activation='sigmoid')(x)
  ```
* **Anti-Overfitting Theory:** By using only `64` neurons and applying `40% Dropout` (randomly turning off 40% of the neurons every training step), the network is physically forced to generalize rather than memorizing the exact drivers in your dataset.

### C. Geometric Feature Extraction (`src/feature_extractor.py`)
This is the core of the "sunglasses-robust" logic.

**1. Yawning (MAR - Mouth Aspect Ratio)**
If eyes are hidden, mouths are not. MediaPipe generates a 468-point 3D mesh over the face.
* We extract points `13` (inner upper lip), `14` (inner lower lip), `78` (left corner), and `308` (right corner).
* **The Math:** MAR is calculated as the sum of vertical lip distances divided by the horizontal lip distance. If `MAR > 0.45` for `8` consecutive frames, the system records a Yawn.

**2. Head Nodding (SolvePnP)**
When tired, drivers experience microsleeps (their head drops forward).
* We grab six 2D points from the webcam frame (nose tip, chin, eye edges, mouth corners).
* We map them against a mathematical **Generic 3D Human Skull Model**.
* Using OpenCV's `solvePnP` (Perspective-n-Point) algorithm, the math solves for the camera's rotational matrix.
* We extract the **Euler Angles**, specifically the **Pitch** (tilting forward/backward). A negative pitch drop beyond `15 degrees` triggers a "Nod."

### D. The Fusion Engine (`src/detector.py`)
It processes the live video.
1. It requests the `cnn_score` from the deep learning model.
2. It requests the `yawn_score` and `head_score` from the MediaPipe extractor.
3. It multiplies each score by their assigned weights (`40%`, `35%`, `25%`) and sums them together.
4. **Temporal Smoothing:** Human movement is jittery. A single frame spike could cause a false alarm. The detector uses a Python `deque` (a sliding window of 30 frames). The final score output to the screen is actually the **Average** over the last 1 second of video. 

### E. The Web Dashboard (`app.py` & `static/js/app.js`)
The user interface is built using Python's **Flask** micro-framework.

```mermaid
sequenceDiagram
    participant Browser
    participant Flask Route /video_feed
    participant DrowsinessDetector
    participant Flask Route /api/status
    
    Browser->>Flask Route /video_feed: <img src="/video_feed">
    loop Every 33ms
        Flask Route /video_feed->>DrowsinessDetector: process_frame()
        DrowsinessDetector-->>Flask Route /video_feed: Rendered Frame + JSON Data
        Flask Route /video_feed->>Flask Route /video_feed: Update global `current_result`
        Flask Route /video_feed-->>Browser: Stream MJPEG Bytes
    end
    
    loop Every 300ms
        Browser->>Flask Route /api/status: Fetch UI Stats via JS
        Flask Route /api/status->>Flask Route /api/status: Read `current_result`
        Flask Route /api/status-->>Browser: JSON Payload
        Browser->>Browser: Update CSS widths & Charts
    end
```
* **MJPEG Streaming:** The video is not a standard `.mp4`. It is a continuous, never-ending stream of individual JPEG images separated by byte boundaries `\r\n\r\n`. 
* **Asynchronous Polling:** While the video streams, a background Javascript thread `fetch()`es the mathematical scores seamlessly and adjusts the CSS bar widths in real-time.

---

## 3. The Full Execution Workflow

To successfully demonstrate this project, you follow the pipeline sequence:

| Step | Command | Explanation |
| :--- | :--- | :--- |
| **1. Extract** | `python run_pipeline.py extract` | Cleans the massive dataset. Strips out useless video frames and saves exactly 135,000 perfectly labelled `drowsy` and `non_drowsy` JPEG images. |
| **2. Train** | `python run_pipeline.py train` | Feeds the 135,000 images into the MobileNetV2 CNN. Adjusts the neural weights over 10 epochs. Saves the resulting brain to `models/drowsiness_cnn.h5`. |
| **3. Evaluate** | `python run_pipeline.py evaluate` | Statistically proves the model works. Takes 20% of the images the AI has never seen before and tests it. Outputs the **Confusion Matrix** and **ROC Curves**. |
| **4. Deploy** | `python app.py` | Turns on the Flask server, loads the `.h5` deep learning model into RAM, turns on your webcam, and begins real-time multi-modal tracking via the `localhost:5000` port. | 

> [!TIP]
> **Summary for your Teacher:**
> 
> "Standard AI fails when drivers block their eyes with sunglasses. My project fixes this by using a Multi-Modal approach. By fusing MobileNet Convolutional Neural Networks for general facial collapse, alongside 3D solvePnP geometric matrices for head drooping and mouth stretching, my system achieves robust fatigue tracking regardless of facial obstructions." 
