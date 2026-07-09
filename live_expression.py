#!/usr/bin/env python3
# live_expression.py
import tkinter as tk
from tkinter import ttk
import PIL.Image, PIL.ImageTk
import os
import cv2
import numpy as np
import onnxruntime as ort
import torch
import torchvision.transforms as T
import torchvision.models as models
from collections import deque

# ========== 【常用调试参数】 ==========
USE_RGB = True           # 表情不准时，改 False 试试
SMOOTH_FPS = 5           # [滑窗滤波] 基础概率平滑帧数
DEBOUNCE_FRAMES = 10     # [防瞬间突变] 新表情必须持续稳定出现多少帧才允许被确立
BOX_ALPHA = 0.4          # [检测框防抖] 滤波系数（0-1 之间，值越小框越平滑不抖动）
EMOTION_CONF_THRESHOLD = 0.50  # 只有超过 50% 才允许更新表情
# ====================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] 运行设备: {device}")

# ========== 1. 自动校准类别顺序 ==========
EMOTION_CLASSES = ['angry', 'happy', 'neutral', 'sadness']

dataset_path = 'dataset_4class'
if os.path.exists(dataset_path):
    subfolders = []
    for item in os.listdir(dataset_path):
        item_path = os.path.join(dataset_path, item)
        if os.path.isdir(item_path) and item not in ['train', 'val', 'test']:
            subfolders.append(item)

    train_path = os.path.join(dataset_path, 'train')
    if os.path.exists(train_path):
        subfolders = [
            d for d in os.listdir(train_path)
            if os.path.isdir(os.path.join(train_path, d))
        ]

    if subfolders:
        EMOTION_CLASSES = sorted(subfolders)
        print(f"[自动对齐成功] 检测到你的训练集原始类别为: {EMOTION_CLASSES}")

# 颜色映射
EMOTION_COLORS = {
    'angry': (0, 0, 255),      # 红
    'anger': (0, 0, 255),
    'happy': (0, 255, 0),      # 绿
    'happiness': (0, 255, 0),
    'neutral': (255, 255, 0),  # 黄
    'sadness': (255, 0, 0),    # 蓝
    'sad': (255, 0, 0)
}

FACE_CONF_THRESHOLD = 0.5
RETINA_INPUT_SIZE = (640, 640)

# ========== 2. 加载表情模型 ==========
print("[INFO] 正在加载表情识别模型 (best_model_4class.pth)...")
try:
    loaded_model = torch.load("best_model_4class.pth", map_location=device)
    if isinstance(loaded_model, dict):
        emotion_model = models.resnet34(num_classes=4)
        emotion_model.load_state_dict(loaded_model)
    else:
        emotion_model = loaded_model
except Exception:
    emotion_model = models.resnet34(num_classes=4)
    emotion_model.load_state_dict(torch.load("best_model_4class.pth", map_location=device))

emotion_model.to(device)
emotion_model.eval()
print("[INFO] 表情分类模型加载成功！")

# ========== 3. 加载人脸检测模型 ==========
print("[INFO] 正在加载人脸检测模型...")
retina_session = ort.InferenceSession(
    "retinaface_model/retinaface.onnx",
    providers=['CPUExecutionProvider']
)
retina_input_name = retina_session.get_inputs()[0].name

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
                    white_cx = [x * steps[k] / RETINA_INPUT_SIZE[1] for x in [j + 0.5]]
                    white_cy = [y * steps[k] / RETINA_INPUT_SIZE[0] for y in [i + 0.5]]
                    for cy, cx in zip(white_cy, white_cx):
                        anchors += [cx, cy, s_kx, s_ky]
    return np.array(anchors).reshape(-1, 4)

priors = generate_priors()

# ========== 4. 预处理与解码 ==========
visual_transform = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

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
    canvas = canvas.transpose(2, 0, 1)
    canvas = np.expand_dims(canvas, axis=0)
    return canvas, scale, pad_h, pad_w

def decode_boxes(loc, priors, variances=[0.1, 0.2]):
    boxes = np.concatenate((
        priors[:, :2] + loc[:, :2] * variances[0] * priors[:, 2:],
        priors[:, 2:] * np.exp(loc[:, 2:] * variances[1])
    ), axis=1)
    boxes[:, :2] -= boxes[:, 2:] / 2
    boxes[:, 2:] += boxes[:, :2]
    return boxes

def predict_emotion_probs(face_roi):
    if USE_RGB:
        face_img = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
    else:
        face_img = face_roi.copy()

    input_tensor = visual_transform(face_img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = emotion_model(input_tensor)[0]
        probabilities = torch.nn.functional.softmax(outputs, dim=0).cpu().numpy()

    return probabilities

# ========== 5. 主循环 ==========
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] 无法打开摄像头！")
        return

    emotion_history = deque(maxlen=SMOOTH_FPS)
    smooth_bbox = None
    no_face_counter = 0

    active_idx = None
    candidate_idx = None
    consecutive_frames = 0

    # 最后一次“确认成功”的表情
    locked_emotion = None
    locked_confidence = 0.0

    print(f"\n[提示] 状态防消抖触发帧率设定为: {DEBOUNCE_FRAMES}")
    print("[提示] 按 'q' 键退出程序。")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        preprocessed, scale, pad_h, pad_w = preprocess_retinaface(frame)
        outputs = retina_session.run(None, {retina_input_name: preprocessed})
        bbox_preds, conf_preds = outputs[0][0], outputs[1][0]
        scores = conf_preds[:, 1] if conf_preds.shape[1] == 2 else conf_preds[:, 0]

        valid = scores > FACE_CONF_THRESHOLD
        face_detected = False

        if np.any(valid):
            boxes = decode_boxes(bbox_preds[valid], priors[valid])
            h, w = frame.shape[:2]
            boxes[:, [0, 2]] = (boxes[:, [0, 2]] * RETINA_INPUT_SIZE[1] - pad_w) / scale
            boxes[:, [1, 3]] = (boxes[:, [1, 3]] * RETINA_INPUT_SIZE[0] - pad_h) / scale
            boxes = np.clip(boxes, [0, 0, 0, 0], [w, h, w, h])

            indices = cv2.dnn.NMSBoxes(
                boxes.tolist(),
                scores[valid].tolist(),
                FACE_CONF_THRESHOLD,
                0.4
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
                    raw_probs = predict_emotion_probs(face_roi)
                    emotion_history.append(raw_probs)

                    average_probs = np.mean(emotion_history, axis=0)
                    instant_idx = np.argmax(average_probs)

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

                    raw_emotion = EMOTION_CLASSES[active_idx]
                    confidence = average_probs[active_idx]

                    clean_emotion = raw_emotion
                    parts = raw_emotion.split('_', 1)
                    if len(parts) > 1 and parts[0].isdigit():
                        clean_emotion = parts[1]

                    # 只有超过阈值才更新“锁定表情”
                    if confidence > EMOTION_CONF_THRESHOLD:
                        locked_emotion = clean_emotion
                        locked_confidence = confidence

                    # 始终画人脸框；如果已有锁定表情，就持续显示上一个有效表情
                    if locked_emotion is not None:
                        color = EMOTION_COLORS.get(locked_emotion.lower(), (255, 255, 255))
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                        text_str = f"{locked_emotion.upper()} ({locked_confidence*100:.1f}%)"
                        cv2.putText(
                            frame,
                            text_str,
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            color,
                            2
                        )
                    else:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

        if not face_detected:
            no_face_counter += 1
            if no_face_counter > 5:
                smooth_bbox = None
                emotion_history.clear()
                active_idx = None
                candidate_idx = None
                consecutive_frames = 0
                locked_emotion = None
                locked_confidence = 0.0

        cv2.imshow('Pure Facial Expression Recognition', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] 预览退出")

if __name__ == "__main__":
    main()
    # ===== 核心改动：模式切换 =====
# 在 main() 函数外，定义全局模式
CURRENT_MODE = "soothing"  # 默认安抚模式

def set_mode(new_mode):
    global CURRENT_MODE
    CURRENT_MODE = new_mode
    print(f"[INFO] 切换模式为: {new_mode}")

# ===== 改动 2：改造你的 Tkinter 窗口构建 =====
# 在你的 main() 函数里，创建窗口时加入按钮
def main():
    # ... 你原本的摄像头初始化代码 ...
    
    # 创建 Tkinter 窗口
    root = tk.Tk()
    root.title("Pure Facial Expression Recognition")
    
    # 用来显示摄像头画面的 Label
    video_label = tk.Label(root)
    video_label.pack()

    # ===== 【新增】创建三个模式切换按钮 =====
    btn_frame = tk.Frame(root)
    btn_frame.pack(pady=10)
    
    # 按钮尺寸设大一点，方便鼠标点击
    btn_style = {'font': ('Microsoft YaHei', 12, 'bold'), 'width': 15, 'height': 1}
    
    tk.Button(btn_frame, text="🌙 安抚模式 (AI开启)", bg="#28a745", fg="white", command=lambda: set_mode("soothing"), **btn_style).pack(side=tk.LEFT, padx=10)
    tk.Button(btn_frame, text="💡 照明模式 (纯白光)", bg="#f39c12", fg="white", command=lambda: set_mode("lighting"), **btn_style).pack(side=tk.LEFT, padx=10)
    tk.Button(btn_frame, text="🌃 夜间模式 (助眠)", bg="#8e44ad", fg="white", command=lambda: set_mode("night"), **btn_style).pack(side=tk.LEFT, padx=10)

    # 定义更新画面的函数
    def update_frame():
        global CURRENT_MODE
        # 读取摄像头帧
        ret, frame = cap.read()
        if ret:
            # 处理你的 AI 识别逻辑 (识别结果)
            # ... (这里放你原本的识别代码) ...

            # ===== 【新增】根据当前模式改变画面 =====
            if CURRENT_MODE == "lighting":
                cv2.putText(frame, "LIGHTING MODE (AI OFF)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                # 模拟照明模式的光效指令
                # send_color_command(255, 255, 230) 

            elif CURRENT_MODE == "night":
                cv2.putText(frame, "NIGHT MODE (Audio Only)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 200), 2)
                # 模拟夜间模式的暗光指令
                # send_color_command(50, 0, 60)

            else:
                # 安抚模式：保持你原本的所有识别代码和标签显示
                # if locked_emotion:
                #    cv2.rectangle(frame, ...)
                pass
            # ==========================================

            # 把 OpenCV 图像转成 Tkinter 兼容格式
            cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
            img = PIL.Image.fromarray(cv2image)
            imgtk = PIL.ImageTk.PhotoImage(image=img)
            video_label.imgtk = imgtk
            video_label.configure(image=imgtk)
        
        # 每 10ms 刷新一次画面
        video_label.after(10, update_frame)

    # 启动画面刷新循环
    update_frame()
    root.mainloop()