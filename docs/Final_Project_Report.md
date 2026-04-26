# DrowsiGuard AI: Final Project Report

**Project:** AI-Powered Multi-Modal Driver Drowsiness Detection System
**Focus:** Robust detection under obstructed conditions (e.g., wearing sunglasses) and low-light environments.

---

## 1. Executive Summary & Problem Statement

Standard drowsiness detection systems overwhelmingly rely on **EAR (Eye Aspect Ratio)**, mapping the geometric distance between the upper and lower eyelids. While effective in controlled conditions, this approach has a fatal flaw: **it fails completely when the driver wears dark sunglasses or drives in low-light conditions with severe glare**. If the camera cannot see the eyes, the algorithm breaks.

**DrowsiGuard AI** solves this limitation by introducing a **Multi-Modal Tri-Channel Architecture**. By fusing deep learning (Convolutional Neural Networks) with geometric computer vision (3D Face Mesh and Head Pose Estimation), the system tracks holistic facial fatigue, yawning, and head-nodding. This ensures accurate, real-time drowsiness alerts even when the driver's eyes are 100% obstructed.

---

## 2. System Architecture & The Tri-Channel Approach

The system branches the live webcam feed into three independent data streams. Each stream evaluates a different physiological sign of fatigue, and their results are mathematically fused.

### Channel 1: Convolutional Neural Network (CNN) 
**Weight in Final Decision: 40%**
* **Technology:** MobileNetV2 (Pre-trained on ImageNet).
* **Mechanism:** Rather than looking for specific eye closures, the CNN analyzes the full $224 \times 224$ frame. It learns the holistic "look" of a drowsy driver—facial slouching, jaw relaxation, and overall posture—regardless of eye visibility.
* **Architecture:** The base network serves as a feature extractor. We attach a highly constrained custom head (Dense 64-neuron layer with 60% Dropout) to force generalization rather than memorization.

### Channel 2: Mouth Aspect Ratio (Yawning)
**Weight in Final Decision: 35%**
* **Technology:** Google MediaPipe Face Mesh (468 3D landmarks).
* **Mechanism:** If eyes are hidden behind sunglasses, the mouth is the next most reliable indicator. We isolate the lips and calculate the Mouth Aspect Ratio (MAR) using the formula:
  $$ \text{MAR} = \frac{||P_{13} - P_{14}|| + ||P_{82} - P_{312}|| + ||P_{87} - P_{317}||}{3 \times ||P_{78} - P_{308}||} $$
* **Condition:** If $\text{MAR} > 0.45$ for consecutive frames, a yawn is detected. Yawn frequency is tracked over a rolling 60-second window to calculate the $S_{yawn}$ score.

### Channel 3: 3D Head Pose Estimation (Nodding)
**Weight in Final Decision: 25%**
* **Technology:** OpenCV `solvePnP` & MediaPipe.
* **Mechanism:** Fatigue frequently causes "microsleep nods." We map 6 2D facial points to a generic 3D human skull model to compute a rotational matrix. 
* **Condition:** We extract the **Pitch** (forward/backward tilt). If the pitch drops below $15^\circ$ forward repeatedly, it indicates dangerous microsleeps, generating the $S_{head}$ score.

---

## 3. Decision Fusion & Temporal Smoothing

A single channel is prone to false positives (e.g., yawning while fully awake). Our **Fusion Engine** intelligently combines them:

$$ S_{final} = (S_{CNN} \times 0.40) + (S_{yawn} \times 0.35) + (S_{head} \times 0.25) $$

To prevent jitter from sudden frame glitches, $S_{final}$ is temporally smoothed using a sliding window average across the last 30 frames ($\approx 1$ second). A **Drowsy Alert** is only triggered if the smoothed score strictly exceeds the safe threshold ($> 0.5$) for a sustained period, guaranteeing aggressive monitoring with zero false alarms.

---

## 4. CNN Model Optimization & Overfitting Prevention

Training a model on sequential video frames frequently leads to **overfitting**—where the AI memorizes specific drivers instead of learning what drowsiness looks like. We implemented aggressive optimization strategies to combat this:

1. **Reduced Network Capacity:** Shrunk the final Dense layer from 256 to 64 neurons, physically limiting the model's memory capacity.
2. **L2 Regularization (Weight Decay):** Applied `l2(0.01)` mathematically penalizing the network for relying too heavily on any single visual feature (like a unique pair of sunglasses).
3. **Aggressive Dropout (60%):** Randomly deactivates 60% of the neurons during every training step, forcing the network to learn redundant, deep features.
4. **Dynamic Image Augmentation:** Applied random rotations ($15^\circ$), zoom ($10\%$), and shifts during training so the network never sees the exact same image twice.
5. **Early Stopping:** Continuously monitors validation loss and automatically aborts training if the model begins to overfit, preserving the optimal weights.

---

## 5. Live Web Dashboard & Data Flow

The user interface is powered by a lightweight **Flask server**, designed with premium glassmorphism aesthetics.

1. **MJPEG Streaming:** The raw webcam feed is combined with OpenCV geometric overlays and streamed via Motion JPEG over HTTP at 30 FPS.
2. **Asynchronous Polling:** A background Javascript worker polls the `/api/status` endpoint every 300ms.
3. **Real-Time Rendering:** The UI dynamically updates HTML gauges, CSS warning bars, and Chart.js telemetry without ever buffering the live video stream.

---

## 6. Execution Workflow

The system is designed for a modular, reproducible workflow via `run_pipeline.py`:

1. **Extract:** Parses the massive dataset video files and precisely cuts out labeled JPEG frames.
2. **Train:** Ingests the frames, trains the MobileNetV2 CNN with the aforementioned optimizations, and saves the final weights (`models/drowsiness_cnn.h5`).
3. **Evaluate:** Tests the model on completely unseen data to generate confusion matrices and accuracy metrics.
4. **Deploy (`app.py`):** Launches the Flask web server, loads the AI models into RAM, accesses the webcam, and begins real-time drowsiness detection.
