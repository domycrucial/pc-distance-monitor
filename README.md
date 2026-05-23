# 📏 PC User Distance Monitor

> Real-time webcam distance alert system for Windows — keeps you at a safe distance from your screen.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-lightgrey) ![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-green)

---

## What It Does

The app uses your webcam to measure how far you are sitting from your screen every single frame. When you get too close it warns you immediately with:

- 🔴 **Red screen overlay** with large "TOO CLOSE! Move back X cm" text
- 🔊 **Repeating beep sound** (every 2 seconds while you are still too close)
- 💬 **Windows popup message** (auto-dismisses after 8 seconds, repeats every 15 seconds)
- ✅ **Green confirmation** when you move back to a safe distance

---

## How Distance Is Measured

The app does **not** use a depth sensor. It uses a simple optical principle:

> Your face appears **wider in pixels** when you are **close**, and **narrower** when you are **far away**.

### Step 1 — Calibration

You sit at your chosen safe distance (default `60 cm`), then press `C`. The camera records how wide your face is in pixels — this becomes the reference measurement.

### Step 2 — Live Estimation

Every frame the app applies this formula:

```
distance_cm = calibrated_cm × (calibration_px ÷ current_px)
```

**Example:** You calibrated at `60 cm` with a face width of `200 px`. Later your face measures `300 px` — the app calculates `60 × (200 ÷ 300) = 40 cm` and knows you moved 20 cm closer.

### Step 3 — Smoothing

A **7-frame moving average** removes per-frame jitter so small head movements don't trigger false alerts.

---

## Installation

### Prerequisites

- Python 3.10 or newer — [python.org/downloads](https://python.org/downloads)
- A working webcam (built-in or USB)
- Windows 10 or 11

### Install packages

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install mediapipe opencv-python numpy
```

### First-run model download *(Tasks API only)*

If MediaPipe 0.10+ is detected, the app automatically downloads `face_landmarker.task` (~9 MB) on the first run. An internet connection is required once.

---

## Running the App

```bash
python app.py
```

### Startup sequence

1. An **intro screen** explains the app — press any key or wait 8 seconds
2. The **calibration screen** opens — measure your distance from screen with a ruler and sit there
3. When your face is detected (green outline appears), press **`C`**
4. A green confirmation banner appears for 2 seconds
5. **Monitoring begins**

---

## Keyboard Controls

| Key | Action |
|-----|--------|
| `C` | Calibrate — locks in your current position as the safe distance |
| `R` | Recalibrate — use after moving your chair or monitor |
| `Q` | Quit the app |

---

## On-Screen Display

The HUD is always visible at the top of the camera window:

| Situation | What You See |
|-----------|-------------|
| ✅ Safe | Green border · "Safe distance" · distance in cm |
| ⚠️ Getting close | Orange border · "Getting close – consider moving back" |
| 🚨 Too close | Red tinted screen · pulsing border · large "TOO CLOSE! Move back X cm" · beep · popup |
| 👁️ Face not detected | Flashing orange border · "FACE NOT DETECTED – Look at camera" |

A **distance bar** below the text shows your position relative to the alert threshold. A yellow marker on the bar shows exactly where the threshold is.

---

## Configuration

Open `app.py` in any text editor and find the `CONFIGURATION` block near the top. Change only the values on the right-hand side.

```python
SAFE_DISTANCE_CM    = 60.0   # Distance you sit at during calibration (cm)
ALERT_DISTANCE_CM   = 50.0   # Alert fires when closer than this (cm)
ALERT_SOUND_EVERY   = 2.0    # Seconds between repeated beeps while too close
POPUP_EVERY_SEC     = 15.0   # Seconds between repeated popups while too close
SMOOTHING_FRAMES    = 7      # Frames averaged to reduce jitter
CAMERA_INDEX        = 0      # Change to 1, 2 … if you have multiple webcams
DETECTION_CONFIDENCE= 0.4    # Lower = detects face in worse conditions (0.1–0.9)
LOW_LIGHT_THRESH    = 75     # Brightness below which image enhancement is applied
```

### Example — Set safe distance to 120 cm

```python
SAFE_DISTANCE_CM    = 120.0
ALERT_DISTANCE_CM   = 100.0
```

> **Rule of thumb:** set `ALERT_DISTANCE_CM` about 15–20 cm less than `SAFE_DISTANCE_CM` so you get a warning before you are dangerously close.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Camera won't open | Close other apps using the camera. Check **Windows Settings → Privacy → Camera** and allow desktop apps. |
| Face not detected | Improve lighting (face a window or lamp). Look straight at the camera. Lower `DETECTION_CONFIDENCE` to `0.3`. |
| No sound | Ensure speakers/headphones are on. `winsound` only works on Windows — do not run from WSL. |
| Distance jumps around | Increase `SMOOTHING_FRAMES` to `10–15`. Make sure your face is well-lit and centred. |
| `mediapipe has no attribute 'solutions'` | Your MediaPipe is version 0.10+. The app handles this automatically — just run it. |
| Model download fails | Check your internet connection. Manually download `face_landmarker.task` from the [MediaPipe model card](https://developers.google.com/mediapipe/solutions/vision/face_landmarker) and place it next to `app.py`. |
| Distance reads too high or low | Recalibrate (press `R`) with a ruler confirming your exact distance. Ensure nothing is obscuring your face. |

---

## How the Backend Is Chosen

The app automatically selects the best available face detection method:

```
MediaPipe 0.10+ Tasks API  ──▶  most accurate, downloads model on first run
        ↓ (if unavailable)
MediaPipe legacy solutions  ──▶  accurate, no download needed
        ↓ (if unavailable)
OpenCV Haar cascade         ──▶  always available, less accurate
```

---

## Requirements

| Package | Purpose |
|---------|---------|
| `mediapipe >= 0.10` | Face landmark detection (primary) |
| `opencv-python >= 4.8` | Camera capture, image processing, Haar fallback |
| `numpy >= 1.24` | Numerical averaging and image operations |
| `tkinter` | Popup alerts — built into Python on Windows |
| `winsound` | Audio beep — built into Python on Windows |

---

## Project Structure

```
pcdistance/
├── app.py                  # Main application
├── requirements.txt        # Python dependencies
├── README.md               # This file          
└── face_landmarker.task    # Auto-downloaded on first run (MediaPipe 0.10+)
```

---

*Built with Python · OpenCV · MediaPipe*