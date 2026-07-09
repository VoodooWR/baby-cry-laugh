#!/usr/bin/env python3
# fusion_system.py - 睡眠模式显示音频输出

import os
import time
import threading
from collections import deque, Counter

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torchvision.transforms as T
import torchvision.models as models

try:
    import sounddevice as sd
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False


# =========================================================
# 1. 模式切换与全局状态
# =========================================================
CURRENT_MODE = "soothing"  # soothing, lighting, sleep
mode_lock = threading.Lock()

# 按钮区域坐标（画在画面顶部）
BTN_Y = 20
BTN_H = 40
BTN_W = 120
BTN_SPACE = 10

def get_btn_x(index):
    return 10 + index * (BTN_W + BTN_SPACE)

BTN_SOOTHING = (get_btn_x(0), BTN_Y, BTN_W, BTN_H)
BTN_LIGHTING = (get_btn_x(1), BTN_Y, BTN_W, BTN_H)
BTN_SLEEP = (get_btn_x(2), BTN_Y, BTN_W, BTN_H)


# =========================================================
# 2. 原有配置
# =========================================================
USE_RGB = True

FACE_CONF_THRESHOLD = 0.5
RETINA_INPUT_SIZE = (640, 640)

SMOOTH_FPS = 5
DEBOUNCE_FRAMES = 8
BOX_ALPHA = 0.4
EMOTION_CONF_THRESHOLD = 0.45

SAMPLE_RATE = 16000
AUDIO_DURATION = 3
TARGET_SAMPLES = SAMPLE_RATE * AUDIO_DURATION
CHUNK_DURATION = 0.5
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)

VOLUME_THRESHOLD = 0.01
AUDIO_VOTE_WINDOW = 5
AUDIO_STABLE_FRAMES = 3

VISUAL_WEAK_TH = 0.45
CRY_STRONG_TH = 0.75
CRY_MID_TH = 0.65
CRY_WITH_SAD_TH = 0.55
LAUGH_STRONG_TH = 0.70
LAUGH_WITH_HAPPY_TH = 0.55

FUSION_HISTORY_SIZE = 5
FUSION_STABLE_FRAMES = 2

AUDIO_CLASS_NAMES = ["baby_cry", "laugh", "noise", "silence"]
EMOTION_CLASSES = ["angry", "happy", "neutral", "sadness"]

EMOTION_COLORS = {
    "angry": (0, 0, 255),
    "happy": (0, 255, 0),
    "neutral": (255, 255, 0),
    "sadness": (255, 0, 0),
    "unknown": (255, 255, 255),
}

AUDIO_COLORS = {
    "baby_cry": (255, 0, 0),
    "laugh": (0, 255, 0),
    "noise": (160, 160, 160),
    "silence": (120, 120, 120),
    "unknown": (255, 255, 255),
}


# =========================================================
# 3. 工具函数与融合逻辑
# =========================================================
def softmax(x):
    x = np.asarray(x, dtype=np.float32)
    e = np.exp(x - np.max(x))
    return e / np.sum(e)

def clean_label(label):
    if label is None:
        return None
    label = str(label).lower()
    
    if label.startswith(tuple(str(i) for i in range(10))):
        parts = label.split("_", 1)
        if len(parts) > 1:
            label = parts[1]

    mapping = {
        "anger": "angry",
        "angry": "angry",
        "happiness": "happy",
        "happy": "happy",
        "neutral": "neutral",
        "sad": "sadness",
        "sadness": "sadness",
        "cry": "baby_cry",
        "babycry": "baby_cry",
        "baby_cry": "baby_cry",
        "laugh": "laugh",
        "laughter": "laugh",
        "noise": "noise",
        "silence": "silence",
    }
    return mapping.get(label, label)


def fuse_once(
    visual_label,
    visual_conf,
    audio_label,
    audio_conf,
    face_detected=True,
    last_stable_label="unknown",
):
    visual_label = clean_label(visual_label)
    audio_label = clean_label(audio_label)

    visual_conf = float(visual_conf or 0.0)
    audio_conf = float(audio_conf or 0.0)

    if not face_detected or visual_label is None:
        if audio_label == "baby_cry" and audio_conf >= CRY_STRONG_TH:
            return "sadness", audio_conf, "audio_cry_no_face"
        return "unknown", 0.0, "no_face"

    if audio_label == "baby_cry" and audio_conf >= CRY_STRONG_TH:
        return "sadness", audio_conf, "audio_cry_strong"

    if (
        visual_label == "sadness"
        and visual_conf >= VISUAL_WEAK_TH
        and audio_label == "baby_cry"
        and audio_conf >= CRY_WITH_SAD_TH
    ):
        fused_conf = min(1.0, 0.55 * visual_conf + 0.45 * audio_conf + 0.10)
        return "sadness", fused_conf, "sadness_plus_cry"

    if (
        visual_conf < VISUAL_WEAK_TH
        and audio_label == "baby_cry"
        and audio_conf >= CRY_MID_TH
    ):
        return "sadness", audio_conf, "weak_visual_cry"

    if (
        visual_label == "happy"
        and visual_conf >= VISUAL_WEAK_TH
        and audio_label == "laugh"
        and audio_conf >= LAUGH_WITH_HAPPY_TH
    ):
        fused_conf = min(1.0, 0.65 * visual_conf + 0.35 * audio_conf + 0.10)
        return "happy", fused_conf, "happy_plus_laugh"

    if (
        visual_conf < VISUAL_WEAK_TH
        and audio_label == "laugh"
        and audio_conf >= LAUGH_STRONG_TH
    ):
        return "happy", audio_conf, "weak_visual_laugh"

    if visual_conf >= VISUAL_WEAK_TH:
        return visual_label, visual_conf, "visual_main"

    return last_stable_label or "unknown", visual_conf, "hold_last"


class FusionSmoother:
    def __init__(self, history_size=FUSION_HISTORY_SIZE, stable_frames=FUSION_STABLE_FRAMES):
        self.history = deque(maxlen=history_size)
        self.stable_frames = stable_frames
        self.current_label = "unknown"
        self.candidate_label = None
        self.candidate_count = 0
        self.current_conf = 0.0
        self.current_reason = "init"

    def update(self, label, conf, reason=""):
        label = label or "unknown"
        conf = float(conf or 0.0)

        self.history.append((label, conf, reason))

        vote_label = Counter(item[0] for item in self.history).most_common(1)[0][0]
        vote_conf = max(item[1] for item in self.history if item[0] == vote_label)
        vote_reason = next(item[2] for item in reversed(self.history) if item[0] == vote_label)

        if vote_label == self.current_label:
            self.current_conf = vote_conf
            self.current_reason = vote_reason
            return self.current_label, self.current_conf, self.current_reason

        if vote_label == self.candidate_label:
            self.candidate_count += 1
        else:
            self.candidate_label = vote_label
            self.candidate_count = 1

        if self.candidate_count >= self.stable_frames:
            self.current_label = self.candidate_label
            self.current_conf = vote_conf
            self.current_reason = vote_reason
            self.candidate_label = None
            self.candidate_count = 0

        return self.current_label, self.current_conf, self.current_reason


class FusionEngine:
    def __init__(self):
        self.smoother = FusionSmoother()

    def update(
        self,
        visual_label=None,
        visual_conf=0.0,
        audio_label=None,
        audio_conf=0.0,
        face_detected=True,
    ):
        raw_label, raw_conf, reason = fuse_once(
            visual_label=visual_label,
            visual_conf=visual_conf,
            audio_label=audio_label,
            audio_conf=audio_conf,
            face_detected=face_detected,
            last_stable_label=self.smoother.current_label,
        )
        return self.smoother.update(raw_label, raw_conf, reason)


# =========================================================
# 4. 视觉模型
# =========================================================
def load_emotion_classes():
    global EMOTION_CLASSES
    dataset_path = "dataset_4class"
    train_path = os.path.join(dataset_path, "train")
    if os.path.exists(train_path):
        subfolders = [d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))]
    elif os.path.exists(dataset_path):
        subfolders = [
            d for d in os.listdir(dataset_path)
            if os.path.isdir(os.path.join(dataset_path, d)) and d not in ["train", "val", "test"]
        ]
    else:
        subfolders = []
    if subfolders:
        EMOTION_CLASSES = sorted(subfolders)
    print("[INFO] Emotion classes:", EMOTION_CLASSES)

def load_emotion_model(device):
    print("[INFO] Loading emotion model: best_model_4class.pth")
    model_path = "best_model_4class.pth"
    if not os.path.exists(model_path):
        raise FileNotFoundError("best_model_4class.pth not found")
    try:
        loaded_model = torch.load(model_path, map_location=device)
        if isinstance(loaded_model, dict):
            model = models.resnet34(num_classes=4)
            model.load_state_dict(loaded_model)
        else:
            model = loaded_model
    except Exception:
        model = models.resnet34(num_classes=4)
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    print("[INFO] Emotion model loaded")
    return model

def load_retinaface():
    model_path = os.path.join("retinaface_model", "retinaface.onnx")
    if not os.path.exists(model_path):
        raise FileNotFoundError("retinaface_model/retinaface.onnx not found")
    print("[INFO] Loading RetinaFace:", model_path)
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    print("[INFO] RetinaFace loaded")
    return session, input_name

def generate_priors():
    min_sizes = [[16, 32], [64, 128], [256, 512]]
    steps = [8, 16, 32]
    feature_maps = [[80, 80], [40, 40], [20, 20]]
    anchors = []
    for k, f in enumerate(feature_maps):
        for i in range(f[0]):
            for j in range(f[1]):
                for min_size in min_sizes[k]:
                    s_kx = min_size / RETINA_INPUT_SIZE[1]
                    s_ky = min_size / RETINA_INPUT_SIZE[0]
                    cx = (j + 0.5) * steps[k] / RETINA_INPUT_SIZE[1]
                    cy = (i + 0.5) * steps[k] / RETINA_INPUT_SIZE[0]
                    anchors += [cx, cy, s_kx, s_ky]
    return np.array(anchors).reshape(-1, 4)

def preprocess_retinaface(image):
    h, w = image.shape[:2]
    scale = min(RETINA_INPUT_SIZE[0] / h, RETINA_INPUT_SIZE[1] / w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(image, (new_w, new_h))
    canvas = np.zeros((RETINA_INPUT_SIZE[0], RETINA_INPUT_SIZE[1], 3), dtype=np.float32)
    pad_h = (RETINA_INPUT_SIZE[0] - new_h) // 2
    pad_w = (RETINA_INPUT_SIZE[1] - new_w) // 2
    canvas[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized.astype(np.float32)
    canvas -= np.array([104, 117, 123], dtype=np.float32)
    return canvas.transpose(2, 0, 1)[np.newaxis, ...], scale, pad_h, pad_w

def decode_boxes(loc, priors, variances=(0.1, 0.2)):
    boxes = np.concatenate(
        (priors[:, :2] + loc[:, :2] * variances[0] * priors[:, 2:],
         priors[:, 2:] * np.exp(loc[:, 2:] * variances[1])),
        axis=1,
    )
    boxes[:, :2] -= boxes[:, 2:] / 2
    boxes[:, 2:] += boxes[:, :2]
    return boxes

visual_transform = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def predict_emotion_probs(face_roi, emotion_model, device):
    if USE_RGB:
        face_img = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
    else:
        face_img = face_roi.copy()
    input_tensor = visual_transform(face_img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = emotion_model(input_tensor)[0]
        probs = torch.nn.functional.softmax(outputs, dim=0).cpu().numpy()
    return probs


# =========================================================
# 5. 音频
# =========================================================
class AudioDetector:
    def __init__(self):
        self.lock = threading.Lock()
        self.label = "silence"
        self.conf = 1.0
        self.volume = 0.0
        self.running = False
        self.thread = None
        self.session = None
        self.input_name = None

    def start(self):
        if not AUDIO_AVAILABLE:
            print("[WARN] sounddevice not installed. Audio disabled.")
            return
        model_path = "cry_detect_e2e_sim.onnx"
        if not os.path.exists(model_path):
            model_path = os.path.join("models", "cry_detect_e2e_sim.onnx")
        if not os.path.exists(model_path):
            print("[WARN] Audio model not found. Audio disabled.")
            return
        print("[INFO] Loading audio model:", model_path)
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        print("[INFO] Audio model loaded")
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False

    def get(self):
        with self.lock:
            return self.label, self.conf, self.volume

    def _set(self, label, conf, volume):
        with self.lock:
            self.label = label
            self.conf = float(conf)
            self.volume = float(volume)

    def _run(self):
        audio_buffer = np.zeros(TARGET_SAMPLES, dtype=np.float32)
        history = []
        stable_label = None
        stable_count = 0

        def callback(indata, frames, t, status):
            if status:
                return
            chunk = indata[:, 0].copy().astype(np.float32)
            audio_buffer[:-len(chunk)] = audio_buffer[len(chunk):]
            audio_buffer[-len(chunk):] = chunk

        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                blocksize=CHUNK_SAMPLES,
                dtype="float32",
                callback=callback,
            ):
                while self.running:
                    time.sleep(CHUNK_DURATION)
                    volume = float(np.abs(audio_buffer).max())
                    if volume < VOLUME_THRESHOLD:
                        history.clear()
                        stable_label = None
                        stable_count = 0
                        self._set("silence", 1.0, volume)
                        continue
                    audio_input = audio_buffer.reshape(1, TARGET_SAMPLES).astype(np.float32)
                    logits = self.session.run(None, {self.input_name: audio_input})[0][0]
                    probs = softmax(logits)
                    pred_idx = int(np.argmax(probs))
                    label = AUDIO_CLASS_NAMES[pred_idx]
                    conf = float(probs[pred_idx])
                    history.append((label, conf))
                    if len(history) > AUDIO_VOTE_WINDOW:
                        history.pop(0)
                    vote_label = Counter(item[0] for item in history).most_common(1)[0][0]
                    vote_conf = max(item[1] for item in history if item[0] == vote_label)
                    if vote_label == stable_label:
                        stable_count += 1
                    else:
                        stable_label = vote_label
                        stable_count = 1
                    if stable_count >= AUDIO_STABLE_FRAMES:
                        self._set(vote_label, vote_conf, volume)
                    else:
                        self._set(label, conf, volume)
        except Exception as e:
            print("[ERROR] Audio detector failed:", e)
            self._set("unknown", 0.0, 0.0)


# =========================================================
# 6. 主函数
# =========================================================
def main():
    print("=" * 60)
    print("Visual + Audio Fusion System (睡眠显示音频结果)")
    print("点击画面上方按钮切换模式")
    print("按 q 退出")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] Device:", device)

    load_emotion_classes()
    emotion_model = load_emotion_model(device)
    retina_session, retina_input_name = load_retinaface()
    priors = generate_priors()

    audio_detector = AudioDetector()
    audio_detector.start()

    fusion_engine = FusionEngine()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera")
        audio_detector.stop()
        return

    emotion_history = deque(maxlen=SMOOTH_FPS)
    smooth_bbox = None
    no_face_counter = 0
    active_idx = None
    candidate_idx = None
    consecutive_frames = 0
    locked_visual_label = None
    locked_visual_conf = 0.0

    # ===== 鼠标回调函数 =====
    def mouse_callback(event, x, y, flags, param):
        global CURRENT_MODE
        if event == cv2.EVENT_LBUTTONDOWN:
            bx1, by1, bw, bh = BTN_SOOTHING
            if bx1 <= x <= bx1+bw and by1 <= y <= by1+bh:
                with mode_lock:
                    CURRENT_MODE = "soothing"
                print("[模式] 切换到 安抚模式")

            bx1, by1, bw, bh = BTN_LIGHTING
            if bx1 <= x <= bx1+bw and by1 <= y <= by1+bh:
                with mode_lock:
                    CURRENT_MODE = "lighting"
                print("[模式] 切换到 照明模式")

            bx1, by1, bw, bh = BTN_SLEEP
            if bx1 <= x <= bx1+bw and by1 <= y <= by1+bh:
                with mode_lock:
                    CURRENT_MODE = "sleep"
                print("[模式] 切换到 睡眠模式")

    cv2.namedWindow("Visual Audio Fusion")
    cv2.setMouseCallback("Visual Audio Fusion", mouse_callback)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        with mode_lock:
            current_mode = CURRENT_MODE

        # ===== 画模式按钮 =====
        color = (0, 200, 0) if current_mode == "soothing" else (80, 80, 80)
        x, y, bw, bh = BTN_SOOTHING
        cv2.rectangle(frame, (x, y), (x+bw, y+bh), color, -1)
        cv2.rectangle(frame, (x, y), (x+bw, y+bh), (255,255,255), 1)
        cv2.putText(frame, "Soothing", (x+15, y+28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        color = (0, 200, 200) if current_mode == "lighting" else (80, 80, 80)
        x, y, bw, bh = BTN_LIGHTING
        cv2.rectangle(frame, (x, y), (x+bw, y+bh), color, -1)
        cv2.rectangle(frame, (x, y), (x+bw, y+bh), (255,255,255), 1)
        cv2.putText(frame, "Lighting", (x+15, y+28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        color = (200, 0, 200) if current_mode == "sleep" else (80, 80, 80)
        x, y, bw, bh = BTN_SLEEP
        cv2.rectangle(frame, (x, y), (x+bw, y+bh), color, -1)
        cv2.rectangle(frame, (x, y), (x+bw, y+bh), (255,255,255), 1)
        cv2.putText(frame, "Sleep", (x+20, y+28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        # ===== 获取音频结果（所有模式都需要） =====
        audio_label, audio_conf, volume = audio_detector.get()

        # ===== 模式逻辑 =====
        if current_mode == "lighting":
            cv2.putText(frame, "[Lighting Mode]", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        elif current_mode == "sleep":
            frame = (frame * 0.4).astype(np.uint8)
            
            # 睡眠模式显示音频识别结果
            if audio_label == "baby_cry" and audio_conf >= 0.75:
                cv2.putText(frame, "ALERT: BABY CRYING!", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
            else:
                cv2.putText(frame, "[Sleep Mode]", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 255), 2)
            
            # 【新增】显示音频识别结果
            audio_color = AUDIO_COLORS.get(audio_label, (255, 255, 255))
            audio_text = f"Audio: {audio_label} {audio_conf * 100:.1f}% vol={volume:.4f}"
            cv2.putText(frame, audio_text, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, audio_color, 2)

        else:
            # ---- 安抚模式 ----
            face_detected = False
            visual_label = None
            visual_conf = 0.0
            box_to_draw = None

            preprocessed, scale, pad_h, pad_w = preprocess_retinaface(frame)
            outputs = retina_session.run(None, {retina_input_name: preprocessed})

            bbox_preds = outputs[0][0]
            conf_preds = outputs[1][0]
            scores = conf_preds[:, 1] if conf_preds.shape[1] == 2 else conf_preds[:, 0]
            valid = scores > FACE_CONF_THRESHOLD

            if np.any(valid):
                boxes = decode_boxes(bbox_preds[valid], priors[valid])
                boxes[:, [0, 2]] = (boxes[:, [0, 2]] * RETINA_INPUT_SIZE[1] - pad_w) / scale
                boxes[:, [1, 3]] = (boxes[:, [1, 3]] * RETINA_INPUT_SIZE[0] - pad_h) / scale
                boxes = np.clip(boxes, [0, 0, 0, 0], [w, h, w, h])

                indices = cv2.dnn.NMSBoxes(
                    boxes.tolist(),
                    scores[valid].tolist(),
                    FACE_CONF_THRESHOLD,
                    0.4,
                )

                if len(indices) > 0:
                    face_detected = True
                    no_face_counter = 0

                    if isinstance(indices, tuple):
                        indices = indices[0]
                    if isinstance(indices, np.ndarray):
                        indices = indices.flatten()

                    best_idx = int(indices[0])
                    raw_x1, raw_y1, raw_x2, raw_y2 = map(int, boxes[best_idx])

                    if smooth_bbox is None:
                        smooth_bbox = [raw_x1, raw_y1, raw_x2, raw_y2]
                    else:
                        smooth_bbox = [
                            int(BOX_ALPHA * raw_x1 + (1 - BOX_ALPHA) * smooth_bbox[0]),
                            int(BOX_ALPHA * raw_y1 + (1 - BOX_ALPHA) * smooth_bbox[1]),
                            int(BOX_ALPHA * raw_x2 + (1 - BOX_ALPHA) * smooth_bbox[2]),
                            int(BOX_ALPHA * raw_y2 + (1 - BOX_ALPHA) * smooth_bbox[3]),
                        ]

                    x1, y1, x2, y2 = smooth_bbox
                    box_to_draw = (x1, y1, x2, y2)

                    box_w = x2 - x1
                    box_h = y2 - y1
                    cx = x1 + box_w // 2
                    cy = y1 + box_h // 2

                    new_h = int(box_h * 0.85)
                    new_w = int(box_w * 0.85)

                    x1_new = max(0, cx - new_w // 2)
                    y1_new = max(0, cy - new_h // 2)
                    x2_new = min(w, cx + new_w // 2)
                    y2_new = min(h, cy + new_h // 2)

                    face_roi = frame[y1_new:y2_new, x1_new:x2_new]

                    if face_roi.size > 0:
                        raw_probs = predict_emotion_probs(face_roi, emotion_model, device)
                        emotion_history.append(raw_probs)

                        avg_probs = np.mean(emotion_history, axis=0)
                        instant_idx = int(np.argmax(avg_probs))

                        if active_idx is None:
                            active_idx = instant_idx
                            candidate_idx = instant_idx
                            consecutive_frames = 0

                        if instant_idx == active_idx:
                            candidate_idx = active_idx
                            consecutive_frames = 0
                        else:
                            if instant_idx == candidate_idx:
                                consecutive_frames += 1
                            else:
                                candidate_idx = instant_idx
                                consecutive_frames = 1

                            if consecutive_frames >= DEBOUNCE_FRAMES:
                                active_idx = candidate_idx
                                consecutive_frames = 0

                        raw_label = EMOTION_CLASSES[active_idx]
                        visual_label = clean_label(raw_label)
                        visual_conf = float(avg_probs[active_idx])

                        if visual_conf >= EMOTION_CONF_THRESHOLD:
                            locked_visual_label = visual_label
                            locked_visual_conf = visual_conf

                        if locked_visual_label is not None:
                            visual_label = locked_visual_label
                            visual_conf = locked_visual_conf

            if not face_detected:
                no_face_counter += 1
                if no_face_counter > 5:
                    smooth_bbox = None
                    emotion_history.clear()
                    active_idx = None
                    candidate_idx = None
                    consecutive_frames = 0
                    locked_visual_label = None
                    locked_visual_conf = 0.0

            fused_label, fused_conf, reason = fusion_engine.update(
                visual_label=visual_label,
                visual_conf=visual_conf,
                audio_label=audio_label,
                audio_conf=audio_conf,
                face_detected=face_detected,
            )

            fused_color = EMOTION_COLORS.get(fused_label, (255, 255, 255))

            if box_to_draw is not None:
                x1, y1, x2, y2 = box_to_draw
                cv2.rectangle(frame, (x1, y1), (x2, y2), fused_color, 2)
                cv2.putText(
                    frame,
                    f"FSION: {fused_label.upper()} {fused_conf * 100:.1f}%",
                    (x1, max(25, y1 - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    fused_color,
                    2,
                )

            visual_text = f"Visual: {visual_label or 'unknown'} {visual_conf * 100:.1f}%"
            audio_text = f"Audio: {audio_label} {audio_conf * 100:.1f}% vol={volume:.4f}"
            fusion_text = f"Fusion: {fused_label} {fused_conf * 100:.1f}% [{reason}]"

            cv2.putText(frame, visual_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            audio_color = AUDIO_COLORS.get(audio_label, (255, 255, 255))
            cv2.putText(frame, audio_text, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.65, audio_color, 2)
            cv2.putText(frame, fusion_text, (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.65, fused_color, 2)

        cv2.imshow("Visual Audio Fusion", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    audio_detector.stop()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Exit")


if __name__ == "__main__":
    main()