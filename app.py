"""
PC User Distance Monitor  –  Windows
=====================================
HOW IT WORKS
------------
1. CALIBRATION  : You sit at your ideal distance (default 60 cm) and press C.
                  The camera measures how wide your face appears in pixels and
                  stores that as the "safe" reference width.

2. MONITORING   : Every frame, the camera measures your current face width.
                  Because a face looks WIDER when you are CLOSER (and NARROWER
                  when you are FURTHER), the app uses the simple formula:

                      distance = calibrated_cm × (calib_px / current_px)

                  A 7-frame moving average smooths out jitter.

3. ALERTS       : When distance < threshold the app:
                    • Draws a full red overlay with large "MOVE BACK!" text
                    • Shows your distance and how far you need to move
                    • Plays a repeating beep until you move back
                    • Shows a Windows popup (non-blocking)
                    • Prints to console

FIXES IN THIS VERSION
----------------------
• Sound now plays REPEATEDLY every 2 s while you are still too close
• On-screen HUD is large, coloured and always visible
• Big "DANGER" overlay with exact instructions when too close
• "SAFE" confirmation message when you move back
• Face detection made more robust (lower confidence threshold + fallback)
• Backend auto-detects MediaPipe version (0.10+ Tasks or legacy solutions)
  and falls back to OpenCV Haar cascade if neither works
• Popup is non-blocking and self-dismisses after 8 s
• Clear calibration screen with countdown after pressing C

Requirements
------------
    pip install opencv-python mediapipe numpy
"""

import sys, os, cv2, numpy as np, time, threading
from collections import deque

# ── winsound (Windows only) ──────────────────────────────────────────────────
try:
    import winsound
    HAS_SOUND = True
except ImportError:
    HAS_SOUND = False
    print("[WARN] winsound unavailable – running without audio alerts.")

# ── tkinter popup ────────────────────────────────────────────────────────────
try:
    import tkinter as tk
    from tkinter import messagebox
    HAS_TK = True
except ImportError:
    HAS_TK = False

# ── MediaPipe detection ──────────────────────────────────────────────────────
mp          = None
_mp_mode    = "none"   # "tasks" | "legacy" | "none"
mp_tasks    = None
mp_vision   = None

try:
    import mediapipe as _mp_lib

    # New Tasks API  (mediapipe >= 0.10)
    try:
        from mediapipe.tasks import python as _mpt
        from mediapipe.tasks.python import vision as _mpv
        mp       = _mp_lib
        mp_tasks = _mpt
        mp_vision= _mpv
        _mp_mode = "tasks"
        print("[INFO] MediaPipe Tasks API (0.10+) detected.")
    except (ImportError, AttributeError):
        pass

    # Legacy solutions API  (mediapipe < 0.10)
    if _mp_mode == "none":
        try:
            _ = _mp_lib.solutions.face_mesh
            mp       = _mp_lib
            _mp_mode = "legacy"
            print("[INFO] MediaPipe legacy solutions API detected.")
        except AttributeError:
            pass

    if _mp_mode == "none":
        print("[WARN] MediaPipe found but no usable API – falling back to Haar.")

except ImportError:
    print("[WARN] mediapipe not installed – falling back to Haar cascade.")
    print("       Install: pip install mediapipe")

# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION  (edit these values to tune the app)
# ═══════════════════════════════════════════════════════════════════════════════
SAFE_DISTANCE_CM    = 160.0   # Ideal distance you calibrate at (cm)
ALERT_DISTANCE_CM   = 140.0   # Alert fires when closer than this (cm)
ALERT_SOUND_EVERY   = 2.0    # Repeat beep every N seconds while too close
POPUP_EVERY_SEC     = 15.0   # Repeat popup every N seconds while too close
SMOOTHING_FRAMES    = 7      # Frames to average (reduces jitter)
MIN_FACE_PX         = 30     # Ignore detections narrower than this (too far)
MAX_FACE_PX         = 500    # Ignore detections wider than this (unrealistic)
DIST_MIN_CM         = 5      # Clamp range – below this is unrealistic
DIST_MAX_CM         = 200    # Clamp range – above this is unrealistic
CAMERA_INDEX        = 0      # 0 = default webcam
DETECTION_CONFIDENCE= 0.4    # Lower = detects face more readily (0.1–0.9)
LOW_LIGHT_THRESH    = 75     # Enhance image when avg brightness below this

WIN = "PC Distance Monitor"

# ═══════════════════════════════════════════════════════════════════════════════
#  STATE
# ═══════════════════════════════════════════════════════════════════════════════
calib_px:         float | None = None   # face width at calibration distance
dist_history:     deque         = deque(maxlen=SMOOTHING_FRAMES)
last_sound_time:  float         = 0.0
last_popup_time:  float         = 0.0
popup_active:     bool          = False
_popup_lock                     = threading.Lock()

# ═══════════════════════════════════════════════════════════════════════════════
#  LOW-LIGHT ENHANCEMENT
# ═══════════════════════════════════════════════════════════════════════════════
def enhance(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if np.mean(gray) >= LOW_LIGHT_THRESH:
        return frame
    # Gamma brighten
    lut = np.array([min(255, int(((i/255.0)**0.6)*255)) for i in range(256)], dtype=np.uint8)
    frame = cv2.LUT(frame, lut)
    # CLAHE contrast
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)

# ═══════════════════════════════════════════════════════════════════════════════
#  SOUND ALERT  –  repeats while user is too close
# ═══════════════════════════════════════════════════════════════════════════════
def maybe_beep(too_close: bool) -> None:
    global last_sound_time
    if not HAS_SOUND or not too_close:
        return
    now = time.time()
    if now - last_sound_time < ALERT_SOUND_EVERY:
        return
    last_sound_time = now
    def _beep():
        for freq, dur in [(900,250),(1100,250),(900,250),(1300,400)]:
            winsound.Beep(freq, dur)
            time.sleep(0.05)
    threading.Thread(target=_beep, daemon=True).start()

# ═══════════════════════════════════════════════════════════════════════════════
#  POPUP ALERT
# ═══════════════════════════════════════════════════════════════════════════════
def _popup_worker(dist_cm: float) -> None:
    global popup_active
    if not HAS_TK:
        with _popup_lock:
            popup_active = False
        return
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        # Auto-dismiss after 8 s
        root.after(8000, root.destroy)
        messagebox.showwarning(
            "⚠️  TOO CLOSE – Move Back!",
            f"You are {dist_cm:.0f} cm from the screen.\n\n"
            f"Safe distance is {SAFE_DISTANCE_CM:.0f} cm.\n"
            f"Please move your chair back NOW.\n\n"
            f"(This window closes automatically in 8 seconds)",
            parent=root,
        )
        try: root.destroy()
        except: pass
    finally:
        with _popup_lock:
            popup_active = False

def maybe_popup(dist_cm: float, too_close: bool) -> None:
    global last_popup_time, popup_active
    if not too_close:
        return
    now = time.time()
    with _popup_lock:
        if popup_active:
            return
        if now - last_popup_time < POPUP_EVERY_SEC:
            return
        last_popup_time = now
        popup_active = True
    threading.Thread(target=_popup_worker, args=(dist_cm,), daemon=True).start()

# ═══════════════════════════════════════════════════════════════════════════════
#  FACE-DETECTION BACKENDS
# ═══════════════════════════════════════════════════════════════════════════════
class _Base:
    def process(self, rgb: np.ndarray):
        """Returns (face_width_px: float|None, bgr_vis: np.ndarray)"""
        raise NotImplementedError
    def release(self): pass


# ── MediaPipe Tasks (0.10+) ──────────────────────────────────────────────────
class _TasksBackend(_Base):
    _MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
                   "face_landmarker/face_landmarker/float16/latest/face_landmarker.task")
    _MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "face_landmarker.task")

    def __init__(self):
        if not os.path.exists(self._MODEL_PATH):
            import urllib.request
            print("[INFO] Downloading face_landmarker model (~9 MB) …")
            urllib.request.urlretrieve(self._MODEL_URL, self._MODEL_PATH)
            print("[INFO] Model ready.")

        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=self._MODEL_PATH),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=DETECTION_CONFIDENCE,
            min_face_presence_confidence=DETECTION_CONFIDENCE,
            min_tracking_confidence=DETECTION_CONFIDENCE,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._lm   = mp_vision.FaceLandmarker.create_from_options(opts)
        self._ts   = 0

    def process(self, rgb: np.ndarray):
        self._ts += 33
        img    = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._lm.detect_for_video(img, self._ts)
        bgr    = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if not result.face_landmarks:
            return None, bgr
        h, w   = rgb.shape[:2]
        lms    = [(lm.x, lm.y) for lm in result.face_landmarks[0]]
        xs     = [x for x,_ in lms]
        fw     = (max(xs)-min(xs))*w
        pts    = np.array([(int(x*w),int(y*h)) for x,y in lms], dtype=np.int32)
        cv2.polylines(bgr, [cv2.convexHull(pts)], True, (0,220,0), 1)
        return fw, bgr

    def release(self): self._lm.close()


# ── MediaPipe Legacy solutions ───────────────────────────────────────────────
class _LegacyBackend(_Base):
    def __init__(self):
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=DETECTION_CONFIDENCE,
            min_tracking_confidence=DETECTION_CONFIDENCE,
        )
        self._draw = mp.solutions.drawing_utils
        self._conn = mp.solutions.face_mesh.FACEMESH_CONTOURS

    def process(self, rgb: np.ndarray):
        res = self._mesh.process(rgb)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if not res.multi_face_landmarks:
            return None, bgr
        h, w = rgb.shape[:2]
        lms  = res.multi_face_landmarks[0]
        xs   = [lm.x for lm in lms.landmark]
        fw   = (max(xs)-min(xs))*w
        self._draw.draw_landmarks(bgr, lms, self._conn,
            landmark_drawing_spec=None,
            connection_drawing_spec=self._draw.DrawingSpec(
                thickness=1, circle_radius=1, color=(0,220,0)))
        return fw, bgr

    def release(self): self._mesh.close()


# ── OpenCV Haar cascade fallback ─────────────────────────────────────────────
class _HaarBackend(_Base):
    def __init__(self):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cc = cv2.CascadeClassifier(path)
        if self._cc.empty():
            raise RuntimeError("haarcascade XML missing from opencv-python install.")

    def process(self, rgb: np.ndarray):
        bgr  = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        faces = self._cc.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4,
            minSize=(MIN_FACE_PX, MIN_FACE_PX))
        if not len(faces):
            return None, bgr
        x,y,w,h = max(faces, key=lambda r: r[2])
        cv2.rectangle(bgr,(x,y),(x+w,y+h),(0,220,0),2)
        return float(w), bgr


def _make_backend() -> _Base:
    if _mp_mode == "tasks":
        try: return _TasksBackend()
        except Exception as e: print(f"[WARN] Tasks backend: {e}")
    if _mp_mode == "legacy":
        try: return _LegacyBackend()
        except Exception as e: print(f"[WARN] Legacy backend: {e}")
    print("[INFO] Using Haar cascade (less accurate, no landmarks).")
    return _HaarBackend()

# ═══════════════════════════════════════════════════════════════════════════════
#  DISTANCE MATHS
# ═══════════════════════════════════════════════════════════════════════════════
def calc_distance(fw_px: float) -> float | None:
    if calib_px is None or calib_px <= 0: return None
    if not (MIN_FACE_PX <= fw_px <= MAX_FACE_PX): return None
    d = SAFE_DISTANCE_CM * (calib_px / fw_px)
    return d if DIST_MIN_CM < d < DIST_MAX_CM else None

def smooth(dist: float) -> float:
    dist_history.append(dist)
    return float(np.mean(dist_history))

# ═══════════════════════════════════════════════════════════════════════════════
#  HUD DRAWING
# ═══════════════════════════════════════════════════════════════════════════════
def _txt(frame, text, pos, scale=0.65, color=(255,255,255), thick=2, shadow=True):
    if shadow:
        cv2.putText(frame, text, (pos[0]+2, pos[1]+2),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thick+1, cv2.LINE_AA)
    cv2.putText(frame, text, pos,
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, dist: float | None, face_found: bool) -> np.ndarray:
    h, w = frame.shape[:2]

    # ── semi-transparent top bar background ─────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0,0), (w, 100), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # ── STATUS PANEL ─────────────────────────────────────────────────────────
    if not face_found:
        # Big warning – face lost
        _txt(frame, "⚠  FACE NOT DETECTED", (10, 40), scale=0.9,
             color=(0,200,255), thick=2)
        _txt(frame, "Look straight at the camera  |  Improve lighting",
             (10, 70), scale=0.6, color=(200,200,200))
        # Flash red border
        if int(time.time()*2) % 2 == 0:
            cv2.rectangle(frame,(0,0),(w-1,h-1),(0,100,255),4)
        _draw_key_hints(frame, w, h)
        return frame

    if dist is None:
        _txt(frame, "Estimating distance …", (10,40), scale=0.8, color=(200,200,0))
        _draw_key_hints(frame, w, h)
        return frame

    too_close = dist < ALERT_DISTANCE_CM
    margin    = dist - ALERT_DISTANCE_CM          # negative when too close
    needed    = ALERT_DISTANCE_CM - dist          # how many cm to move back

    # Colour scheme
    if too_close:
        main_col = (0, 0, 255)      # red
        status   = f"DANGER: Move back {needed:.0f} cm NOW!"
    elif dist < ALERT_DISTANCE_CM + 10:
        main_col = (0, 180, 255)    # orange – close to threshold
        status   = f"Getting close – consider moving back"
    else:
        main_col = (0, 220, 80)     # green – safe
        status   = f"✔  Safe distance"

    # ── Red danger overlay when too close ────────────────────────────────────
    if too_close:
        danger_ov = frame.copy()
        cv2.rectangle(danger_ov, (0,0), (w,h), (0,0,180), -1)
        cv2.addWeighted(danger_ov, 0.18, frame, 0.82, 0, frame)

        # Pulsing border
        pulse = int(time.time()*3) % 2
        border_col = (0,0,255) if pulse else (0,0,180)
        cv2.rectangle(frame,(0,0),(w-1,h-1), border_col, 10)

        # Large centred warning
        msg1 = "  TOO CLOSE!  "
        msg2 = f"Move back {needed:.0f} cm"
        (_tw1,_th1),_ = cv2.getTextSize(msg1, cv2.FONT_HERSHEY_DUPLEX, 1.2, 2)
        (_tw2,_th2),_ = cv2.getTextSize(msg2, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        bg_y = h//2 - 55
        cv2.rectangle(frame,(w//2-_tw1//2-15, bg_y-10),
                             (w//2+_tw1//2+15, bg_y+_th1+_th2+30),(0,0,0),-1)
        cv2.putText(frame, msg1,(w//2-_tw1//2, bg_y+_th1),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2,(0,0,255),3,cv2.LINE_AA)
        cv2.putText(frame, msg2,(w//2-_tw2//2, bg_y+_th1+_th2+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,(255,255,255),2,cv2.LINE_AA)
    else:
        # Green safe border
        cv2.rectangle(frame,(0,0),(w-1,h-1), main_col, 3)

    # ── Distance readout ─────────────────────────────────────────────────────
    _txt(frame, f"Distance: {dist:.1f} cm", (10, 38), scale=1.0,
         color=main_col, thick=2)
    _txt(frame, status, (10, 68), scale=0.65, color=main_col)

    # ── Distance bar ─────────────────────────────────────────────────────────
    bx, by, bw, bh = 10, 80, w-20, 12
    cv2.rectangle(frame,(bx,by),(bx+bw,by+bh),(50,50,50),-1)
    ratio   = min(dist / (ALERT_DISTANCE_CM * 2.5), 1.0)
    filled  = max(4, int(bw * ratio))
    cv2.rectangle(frame,(bx,by),(bx+filled,by+bh), main_col,-1)
    # threshold marker
    tx = bx + int(bw * (ALERT_DISTANCE_CM / (ALERT_DISTANCE_CM*2.5)))
    cv2.line(frame,(tx,by-3),(tx,by+bh+3),(255,255,0),2)
    _txt(frame,"←safe threshold", (tx+4, by+bh-1), scale=0.4,
         color=(255,255,0), thick=1, shadow=False)

    _draw_key_hints(frame, w, h)
    return frame


def _draw_key_hints(frame, w, h):
    _txt(frame, "C: Calibrate  |  R: Recalibrate  |  Q: Quit",
         (10, h-12), scale=0.48, color=(180,180,180), thick=1)


# ═══════════════════════════════════════════════════════════════════════════════
#  HOW-IT-WORKS EXPLANATION SCREEN  (shown once at startup)
# ═══════════════════════════════════════════════════════════════════════════════
def show_intro(cap: cv2.VideoCapture):
    lines = [
        ("HOW THIS APP WORKS", 0.85, (0,220,255)),
        ("", 0.5, (200,200,200)),
        ("1. CALIBRATION", 0.7, (0,255,100)),
        ("   Sit at your ideal distance from the screen.", 0.55, (200,200,200)),
        (f"   Default = {SAFE_DISTANCE_CM:.0f} cm.  Press C to lock that in.", 0.55, (200,200,200)),
        ("", 0.5, (200,200,200)),
        ("2. HOW DISTANCE IS MEASURED", 0.7, (0,255,100)),
        ("   Your face appears WIDER when close, NARROWER when far.", 0.55, (200,200,200)),
        ("   distance = calibrated_cm x (calib_px / current_px)", 0.5, (180,220,255)),
        ("", 0.5, (200,200,200)),
        ("3. ALERTS", 0.7, (0,255,100)),
        (f"   If you are closer than {ALERT_DISTANCE_CM:.0f} cm:", 0.55, (200,200,200)),
        ("   ▸ Red screen overlay + large text", 0.55, (0,100,255)),
        ("   ▸ Repeating beep sound", 0.55, (0,100,255)),
        ("   ▸ Windows popup message", 0.55, (0,100,255)),
        ("", 0.5, (200,200,200)),
        ("Press any key or wait 8 s to continue …", 0.65, (255,220,0)),
    ]
    deadline = time.time() + 8.0
    while time.time() < deadline:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.02); continue
        frame = enhance(frame)
        # dark overlay
        dark = np.zeros_like(frame)
        cv2.addWeighted(dark, 0.65, frame, 0.35, 0, frame)
        y = 30
        for text, scale, color in lines:
            if text:
                cv2.putText(frame, text,(20,y),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), 3, cv2.LINE_AA)
                cv2.putText(frame, text,(20,y),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
            y += int(scale * 38) + 4
        cv2.imshow(WIN, frame)
        if cv2.waitKey(30) & 0xFF != 255:
            break


# ═══════════════════════════════════════════════════════════════════════════════
#  CALIBRATION SCREEN
# ═══════════════════════════════════════════════════════════════════════════════
def run_calibration(cap: cv2.VideoCapture, backend: _Base) -> bool:
    global calib_px
    dist_history.clear()
    last_fw = None
    print(f"\n[CALIBRATION] Sit exactly {SAFE_DISTANCE_CM:.0f} cm from the screen.")
    print("              Press C when ready, Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret: time.sleep(0.01); continue
        rgb         = cv2.cvtColor(enhance(frame), cv2.COLOR_BGR2RGB)
        fw, vis     = backend.process(rgb)
        h, w        = vis.shape[:2]
        last_fw     = fw

        # Background
        ov = vis.copy()
        cv2.rectangle(ov,(0,0),(w,110),(0,0,0),-1)
        cv2.addWeighted(ov,0.6,vis,0.4,0,vis)

        _txt(vis, "CALIBRATION MODE", (10,32), scale=0.85, color=(0,220,255))
        _txt(vis, f"Sit exactly {SAFE_DISTANCE_CM:.0f} cm away, look at the camera, then press C",
             (10,60), scale=0.55, color=(200,200,200))

        if fw is not None:
            _txt(vis, f"Face detected  –  width {fw:.0f} px", (10,90),
                 scale=0.6, color=(0,220,80))
            _txt(vis, "Press C to CALIBRATE", (w//2-120, h//2),
                 scale=0.85, color=(0,255,0), thick=2)
        else:
            _txt(vis, "No face detected – look straight at the camera",
                 (10,90), scale=0.6, color=(0,60,255))
            if int(time.time()*2)%2==0:
                cv2.rectangle(vis,(0,0),(w-1,h-1),(0,60,255),4)

        _txt(vis, "Q: Quit", (10,h-12), scale=0.45, color=(150,150,150), thick=1)
        cv2.imshow(WIN, vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("c") and last_fw is not None:
            calib_px = last_fw
            print(f"[OK] Calibrated: {SAFE_DISTANCE_CM} cm  =  {calib_px:.1f} px face width")
            # Show 2-second confirmation
            t0 = time.time()
            while time.time()-t0 < 2.0:
                ret, f = cap.read()
                if not ret: break
                f = enhance(f)
                h2,w2 = f.shape[:2]
                cv2.rectangle(f,(0,0),(w2-1,h2-1),(0,220,80),6)
                _txt(f,"✔  CALIBRATION SAVED – Monitoring begins …",
                     (20,h2//2), scale=0.85, color=(0,255,100), thick=2)
                cv2.imshow(WIN, f)
                cv2.waitKey(30)
            return True
        elif key == ord("q"):
            return False


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    print("="*55)
    print("  PC USER DISTANCE MONITOR")
    print("="*55)
    print(f"  Safe distance  : {SAFE_DISTANCE_CM} cm")
    print(f"  Alert threshold: {ALERT_DISTANCE_CM} cm")
    print(f"  Sound repeat   : every {ALERT_SOUND_EVERY} s while too close")
    print(f"  Popup repeat   : every {POPUP_EVERY_SEC} s while too close")
    print()

    # ── Camera ──────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera. Ensure:")
        print("  • No other app is using the camera")
        print("  • Camera privacy is enabled in Windows Settings → Privacy → Camera")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS,          30)

    # ── Backend ──────────────────────────────────────────────────────────────
    backend = _make_backend()

    # ── Intro screen ─────────────────────────────────────────────────────────
    show_intro(cap)

    # ── Calibration ──────────────────────────────────────────────────────────
    if not run_calibration(cap, backend):
        backend.release(); cap.release(); cv2.destroyAllWindows(); sys.exit(0)

    print("[INFO] Monitoring started.  Q=quit  R=recalibrate\n")

    # ── Monitoring loop ───────────────────────────────────────────────────────
    no_face_frames = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.03); continue

        rgb         = cv2.cvtColor(enhance(frame), cv2.COLOR_BGR2RGB)
        fw, vis     = backend.process(rgb)

        dist        = None
        face_found  = fw is not None

        if face_found:
            raw = calc_distance(fw)
            if raw is not None:
                dist = smooth(raw)
                too_close = dist < ALERT_DISTANCE_CM
                maybe_beep(too_close)
                maybe_popup(dist, too_close)
            no_face_frames = 0
        else:
            no_face_frames += 1
            # If face missing > 30 frames (~1 s), clear smoothing so stale
            # values don't keep driving alerts
            if no_face_frames > 30:
                dist_history.clear()

        vis = draw_hud(vis, dist, face_found)
        cv2.imshow(WIN, vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in (ord("r"), ord("c")):
            dist_history.clear()
            if not run_calibration(cap, backend):
                break
            print("[INFO] Recalibrated. Resuming monitoring.\n")

    backend.release()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Monitor stopped.")


if __name__ == "__main__":
    main()