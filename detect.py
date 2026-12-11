# Drowsiness detection: camera -> face -> eyes closed or yawning -> alarm.
import os, sys, time, urllib.request
import cv2
import numpy as np
import mediapipe as mp
import onnxruntime
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

CAMERA = 0
EAR_LIMIT = 0.10
MAR_LIMIT = 0.6
WARN_AFTER = 0.5
DANGER_AFTER = 1.0
YAWN_AFTER = 1.5
MODES = ["EAR", "CNN", "BOTH"]
MODE = "EAR"

# MediaPipe face points: six around each eye, then the mouth corners and lips.
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH_CORNERS = (61, 291)
MOUTH_PAIRS = [(81, 178), (13, 14), (311, 402)]

HERE = os.path.dirname(os.path.abspath(__file__))
FACE_MODEL = os.path.join(HERE, "face_landmarker.task")
FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task")


def dist(a, b):
    return float(np.linalg.norm(a - b))


def ear_of(p):
    height = dist(p[1], p[5]) + dist(p[2], p[4])
    width = dist(p[0], p[3])
    return height / (2 * width)


def mar_of(face, w, h):
    def point(i):
        return np.array([face[i].x * w, face[i].y * h])

    width = dist(point(MOUTH_CORNERS[0]), point(MOUTH_CORNERS[1]))
    height = 0.0
    for top, bottom in MOUTH_PAIRS:
        height += dist(point(top), point(bottom))
    return height / (2 * width)


def eye_points(face, ids, w, h):
    return np.array([[face[i].x * w, face[i].y * h] for i in ids])


def open_prob(cnn, gray, pts):
    cx, cy = pts.mean(axis=0)
    # a square box around the eye, a bit wider than the eye itself
    half = (pts[:, 0].max() - pts[:, 0].min()) * 0.9
    x1, x2 = max(int(cx - half), 0), int(cx + half)
    y1, y2 = max(int(cy - half), 0), int(cy + half)
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    x = cv2.resize(crop, (64, 64)).astype(np.float32) / 255.0
    logit = cnn.run(None, {"x": x[None, None]})[0][0, 0]
    return float(1 / (1 + np.exp(-logit)))


def eyes_closed(mode, ear, p_open):
    ear_closed = ear < EAR_LIMIT
    if mode == "EAR" or p_open is None:
        return ear_closed
    cnn_closed = p_open < 0.5
    if mode == "CNN":
        return cnn_closed
    return ear_closed or cnn_closed


class Timers:
    def __init__(self):
        self.closed_since = None
        self.mouth_since = None
        self.yawns = 0
        self.counted = False

    def update(self, now, closed, mar):
        if not closed:
            self.closed_since = None
        elif self.closed_since is None:
            self.closed_since = now
        closed_for = 0.0 if self.closed_since is None else now - self.closed_since

        if mar > MAR_LIMIT:
            if self.mouth_since is None:
                self.mouth_since = now
            if now - self.mouth_since >= YAWN_AFTER and not self.counted:
                self.counted = True
                self.yawns += 1
        else:
            self.mouth_since = None
            self.counted = False

        if closed_for >= DANGER_AFTER:
            return "DANGER"
        if closed_for >= WARN_AFTER or self.counted:
            return "WARNING"
        return "ALERT"


def beep():
    import threading

    def tone():
        try:
            import winsound
            winsound.Beep(1000, 200)
        except Exception:
            print("\a", end="", flush=True)

    threading.Thread(target=tone, daemon=True).start()


COLORS = {"ALERT": (0, 200, 0), "WARNING": (0, 165, 255), "DANGER": (0, 0, 255), "NO FACE": (150, 150, 150)}
LABELS = {"ALERT": "NO SIGN DETECTED", "WARNING": "SIGN DETECTED", "DANGER": "DROWSY SIGN!", "NO FACE": "NO FACE"}


def main():
    global MODE
    video = sys.argv[sys.argv.index("--video") + 1] if "--video" in sys.argv else None
    cam = cv2.VideoCapture(video if video else CAMERA)
    if not cam.isOpened():
        raise SystemExit("Cannot open the camera. Close other programs using it, or set CAMERA = 1.")
    if not os.path.exists(FACE_MODEL):
        print("Downloading the face model (one time, about 4 MB)...")
        urllib.request.urlretrieve(FACE_URL, FACE_MODEL)

    face_finder = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL),
        running_mode=vision.RunningMode.VIDEO, num_faces=1))
    cnn = onnxruntime.InferenceSession(os.path.join(HERE, "eye_cnn.onnx"), providers=["CPUExecutionProvider"])
    timers = Timers()
    start, frames = time.time(), 0
    last = None
    last_beep = 0

    while True:
        ok, frame = cam.read()
        if not ok:
            break
        if not video:
            frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        now = time.time() if not video else frames / 30.0
        stamp = int(now * 1000) if video else int((now - start) * 1000)
        result = face_finder.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), stamp)

        info = ""
        if result.face_landmarks:
            face = result.face_landmarks[0]
            left = eye_points(face, LEFT_EYE, w, h)
            right = eye_points(face, RIGHT_EYE, w, h)
            ear = (ear_of(left) + ear_of(right)) / 2
            mar = mar_of(face, w, h)
            probs = [p for p in (open_prob(cnn, gray, left), open_prob(cnn, gray, right)) if p is not None]
            p_open = float(np.mean(probs)) if probs else None
            level = timers.update(now, eyes_closed(MODE, ear, p_open), mar)
            info = f"EAR {ear:.2f}  MAR {mar:.2f}  CNN P(open) {p_open if p_open is None else round(p_open, 2)}"
        else:
            level = "NO FACE"
            timers.update(now, False, 0.0)

        # if level == "DANGER":
        #     beep()
        if level == "DANGER" and time.time() - last_beep > 0.1:
            beep()
            last_beep = time.time()
            
        if video and level != last:
            print(f"t={now:5.1f}s  {level}  {info}")
            last = level

        cv2.putText(frame, LABELS[level], (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLORS[level], 3)
        cv2.putText(frame, info, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Yawns: {timers.yawns}   Eye mode: {MODE} (m to change)", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        frames += 1
        if not os.environ.get("NO_WINDOW"):
            cv2.imshow("Drowsiness detection (q = quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m"):
                MODE = MODES[(MODES.index(MODE) + 1) % 3]

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
