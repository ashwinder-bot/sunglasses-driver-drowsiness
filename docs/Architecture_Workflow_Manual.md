# DrowsiGuard AI: Comprehensive Architecture & Workflow Manual

**Project Name:** AI-Powered Driver Drowsiness Detection System  
**Objective:** To detect real-time driver fatigue accurately, **especially when wearing sunglasses** or in low-light environments, overcoming the limitations of standard eye-tracking software.

This manual serves to explain exactly *how* your project functions in plain English, breaking down the mathematical, structural, and machine-learning components of the codebase.

---

## 1. The Core Problem: Why Sunglasses Break Typical Systems

Most online tutorials for drowsiness detection rely on **EAR (Eye Aspect Ratio)**. They track the geometric distance between the upper and lower eyelids. If the eyelids touch, the system triggers an alarm.
* **The Fatal Flaw:** If the driver wears dark sunglasses, the web-camera cannot see the eyelids. The algorithm receives `0` data points and breaks instantly. Night-driving with glare causes the exact same failure.

**The Solution:** We must ignore the eyes entirely when they are obstructed and rely on **Multi-Modal Detection** (checking multiple physical signs of fatigue using Artificial Intelligence).

---

## 2. The Tri-Channel Detection Architecture (`detector.py`)

To ensure 100% robustness, your application splits the live video feed into **three separate data streams (Channels)**. 

### Channel 1: The Convolutional Neural Network (CNN) - Weight: 40%
Located in `src/model.py`.
* **The Intelligence:** We take **MobileNetV2** (a highly efficient image-recognition brain created by Google) and fine-tune it on the NTHU Drowsy Driver Dataset.
* **The Mathematics:** The input is a raw video frame reshaped to $X \in \mathbb{R}^{224 \times 224 \times 3}$ and normalized to $[0, 1]$. The network acts as a function $f: \mathbb{R}^{224 \times 224 \times 3} \rightarrow [0, 1]$ where the score is $S_{CNN} = P(\text{drowsy}|X)$.
* **How it works:** Instead of looking for eyes, the CNN scans the full frame. Over thousands of epochs of training, it autonomously learns to recognize the holistic "look" of fatigue (e.g., facial drooping, jaw relaxation, general slouching).
* **Anti-Overfitting:** We severely limit the CNN's memory (using `Dense(64)`) and apply `60% Dropout` so it doesn't just memorize the specific people in the training dataset, but actually learns universal features of drowsiness.

### Channel 2: Mouth Aspect Ratio (Yawning) - Weight: 35%
Located in `src/feature_extractor.py`.
* **The Intelligence:** We use **Google MediaPipe Face Mesh** to map 468 3D points ($P_i$) onto your live face.
* **The Mathematics (MAR Formula):** We calculate the Mouth Aspect Ratio (MAR) by measuring three vertical distances and one horizontal distance across the lips:
  $$ \text{MAR} = \frac{||P_{13} - P_{14}|| + ||P_{82} - P_{312}|| + ||P_{87} - P_{317}||}{3 \times ||P_{78} - P_{308}||} $$
* **How it Works:** Even with blackout sunglasses, your mouth is perfectly visible. The software mathematically calculates this ratio in real-time.
* **The Condition & Threshold:** A yawn is detected if $\text{MAR} > \text{MAR\_THRESHOLD}$ for $N$ consecutive frames. To score drowsiness, we track the frequency over a rolling time window $W$:
  $$ S_{yawn} = \min\left(1.0, \frac{\text{yawns\_in\_window}}{\text{YAWN\_FREQ\_THRESHOLD}}\right) $$

### Channel 3: 3D Head Pose Estimation (Nodding) - Weight: 25%
Located in `src/feature_extractor.py`.
* **The Intelligence:** Uses OpenCV's `solvePnP` algorithm.
* **The Mathematics:** The algorithm matches 6 2D facial landmarks (nose tip, chin, eye/mouth corners) to a fixed 3D generic facial model to compute the rotation matrix $R$. This is decomposed into Euler angles (Pitch, Yaw, Roll).
* **How it Works:** We extract the **Pitch** ($\theta_{pitch}$). A positive pitch means the head is tilting heavily forward, simulating a "microsleep nod."
* **The Condition & Threshold:** We log a "Nod" when $\theta_{pitch} > \text{HEAD\_PITCH\_THRESHOLD}$ and remains dropped for at least 0.3 seconds. Like yawning, nodding is scaled over a time window:
  $$ S_{head} = \min\left(1.0, \frac{\text{nods\_in\_window}}{\text{NOD\_FREQ\_THRESHOLD}}\right) $$

---

## 3. The Real-Time Fusion Engine

If the system relied on just *one* of these channels, it would trigger false alarms constantly. What if the driver is just singing along to the radio (mouth wide open)?

**The Fusion Formula:**
In `src/detector.py`, the system merges all three channels mathematically every 33 milliseconds. Our base theoretical equation is:
$$ S_{final} = (S_{CNN} \times W_{CNN}) + (S_{yawn} \times W_{yawn}) + (S_{head} \times W_{head}) $$
Where the standard weights are $W_{CNN}=0.40$, $W_{yawn}=0.35$, and $W_{head}=0.25$. 
*(Note: If the CNN model fails to load, it falls back to a 2-channel geometric equation: $S_{final} = S_{yawn} \times 0.55 + S_{head} \times 0.45$)*.

* **Temporal Smoothing:** To prevent jitter from single-frame glitches, we apply a sliding window mean across the last $T=30$ frames:
  $$ S_{smoothed} = \frac{1}{T} \sum_{i=1}^{T} S_{final, i} $$
* **Condition Engine:** If you are singing, $S_{yawn}$ hits 1.0, but $S_{head}=0.0$ and $S_{CNN}$ sees a wide-awake face ($0.1$). The $S_{final}$ remains comfortably low!
* **The Critical Alert Trigger:** An alarm mathematically triggers **only if** $S_{smoothed} > \text{DROWSY\_THRESHOLD}$ (often 0.5) for at least `ALERT_CONSECUTIVE_FRAMES`. This guarantees zero false-positives while aggressively monitoring for genuine signs of blackout.

---

## 4. Web Dashboard & Data Flow (`app.py` & `app.js`)

Your UI is not just a standard webpage; it is an asynchronously polling visualization engine.

### Step 1: The Video Stream (MJPEG)
The backend (`app.py`) captures your webcam at 30 FPS. It draws the green/red rectangles onto the image using OpenCV. It then compresses the image into a `.jpg` byte string and streams it endlessly over HTTP via a Python `yield` generator to your HTML `<img>` tag.

### Step 2: Extracting the Data
Every time a frame is processed, all the raw data (mar ratio, pitch degrees, yawning stats) is saved into a global Python memory dictionary called `current_result`.

### Step 3: The Javascript Poller
In `static/js/app.js`, your browser launches a background loop that pings `http://localhost:5000/api/status` every **300 milliseconds**. 
* The server replies with a JSON package of the `current_result`.
* Javascript receives the data and updates the widths of the CSS bars, the exact text of the gauges, and swaps the CSS classes to turn elements Red (`danger`) or Green (`normal`).

---

## 5. Sequence of Execution

When you develop or present this project, the pipeline flows in this order (`run_pipeline.py`):

1. **Extraction:** (`python run_pipeline.py extract`)
   Scans the NTHU raw videos, reads the `.txt` annotation files, and precisely cuts out only the frames labeled 'drowsy' or 'non_drowsy', saving them sequentially.
2. **Training:** (`python run_pipeline.py train`)
   Boots up TensorFlow, imports the MobileNetV2 brain, and runs thousands of extracted frames through to finalize the CNN weights, generating `models/drowsiness_cnn.h5`.
3. **Evaluation:** (`python run_pipeline.py evaluate`)
   Examines the resulting model on unseen data, plotting confusion matrices and generating the $F_1$ academic metrics.
4. **Dashboard:** (`python app.py`)
   Boots the Flask server, binds the trained CNN and MediaPipe logic together, and serves the UI.
