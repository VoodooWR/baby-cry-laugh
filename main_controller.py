"""
婴儿安抚系统 - 主控制逻辑 (RK3588)

核心逻辑:
  板子启动 → 等待语音命令
    "一键照明" → LED全亮
    "关灯"     → LED关闭
    "安抚模式" → 启动视觉+声音模型，检测哭笑驱动LED和音乐
    "退出安抚" → 停止模型，回到待机

状态机:
  ┌──────────┐
  │  待机     │ ← 板子启动 / "关灯" / "退出安抚"
  │ (只听语音) │
  └────┬─────┘
       │
  "一键照明"        "安抚模式"
       │                 │
  ┌────▼────┐      ┌─────▼──────┐
  │ 一键照明  │      │  安抚模式    │ ← 视觉+声音模型运行
  │ LED全亮  │      │ 检测哭笑...  │
  └────┬────┘      └──┬────┬────┘
       │              │    │
  "关灯"          检测到哭  检测到笑
       │              │    │
       │         ┌────▼┐ ┌─▼────┐
       │         │哭泣安抚│ │开心状态│
       │         │暖橙呼吸│ │彩虹灯 │
       │         │安抚音乐│ │儿歌   │
       │         └─────┘ └──────┘
       │              │    │
       │         安静3秒后回到安抚模式继续检测
       │
  回到待机

硬件驱动:
  LED: PWM (3路RGB) 或 WS2812 (灯带)
  音乐: mpg123 (mp3) / aplay (wav)
  麦克风: sounddevice (USB/I2S)
  摄像头: 同学提供接口
  语音识别: Vosk 离线中文
  声音模型: RKNN cry_detect_e2e_sim.rknn
  视觉模型: RKNN face_expression.rknn

依赖(RK3588板子):
  apt install alsa-utils mpg123
  pip install rknnlite2 numpy vosk sounddevice

目录结构:
  /opt/baby-soothe/
  ├── main_controller.py
  ├── models/
  │   ├── cry_detect_e2e_sim.rknn
  │   └── face_expression.rknn
  ├── music/
  │   ├── soothe.mp3
  │   ├── happy.mp3
  │   └── lullaby.mp3
  └── vosk-model/
      └── (vosk-model-small-cn-0.22)
"""

import os
import sys
import time
import json
import subprocess
import threading
import numpy as np
from enum import Enum
from dataclasses import dataclass
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MUSIC_DIR = os.path.join(BASE_DIR, "music")
VOSK_MODEL_DIR = os.path.join(BASE_DIR, "vosk-model")


# ============================================================
# 状态定义
# ============================================================
class State(Enum):
    STANDBY = "待机"
    LIGHT_ON = "照明"
    SOOTHE = "安抚检测"
    CRYING = "哭泣安抚"
    HAPPY = "开心状态"


@dataclass
class DetectionResult:
    label: str
    confidence: float


# ============================================================
# 1. LED 控制器
# ============================================================
class LEDController:
    """
    支持 PWM RGB LED 和 WS2812 灯带

    PWM 接线: GPIO_PWM_R/G/B -> RGB LED
    WS2812 接线: GPIO_DATA -> DIN, 5V -> VCC, GND -> GND
    """

    PWM_PERIOD = 10000000
    WS2812_LED_COUNT = 12
    WS2812_GPIO_PIN = 18

    def __init__(self, led_type="pwm", pwm_chips=None, simulate=False):
        self.simulate = simulate
        self.led_type = led_type
        self.pwm_chips = pwm_chips or [0, 1, 2]
        self._breathing = False
        self._breath_thread = None
        self._pwm_ok = False
        self._ws_strip = None

        if not simulate:
            if led_type == "ws2812":
                self._init_ws2812()
            else:
                self._init_pwm()

    def _init_pwm(self):
        try:
            for chip in self.pwm_chips:
                export = f"/sys/class/pwm/pwmchip{chip}/export"
                if not os.path.exists(f"/sys/class/pwm/pwmchip{chip}/pwm0"):
                    with open(export, 'w') as f:
                        f.write('0')
                d = f"/sys/class/pwm/pwmchip{chip}/pwm0"
                with open(os.path.join(d, 'period'), 'w') as f:
                    f.write(str(self.PWM_PERIOD))
                with open(os.path.join(d, 'enable'), 'w') as f:
                    f.write('1')
            self._pwm_ok = True
            print("✅ LED PWM 初始化成功")
        except Exception as e:
            print(f"⚠️ PWM 初始化失败，模拟模式: {e}")
            self.simulate = True

    def _init_ws2812(self):
        try:
            from rpi_ws281x import PixelStrip
            self._ws_strip = PixelStrip(
                self.WS2812_LED_COUNT, self.WS2812_GPIO_PIN, 800000, 10, False, 255, 0
            )
            self._ws_strip.begin()
            print("✅ WS2812 灯带初始化成功")
        except Exception as e:
            print(f"⚠️ WS2812 初始化失败，模拟模式: {e}")
            self.simulate = True

    def set_color(self, r, g, b, brightness=1.0):
        self._breathing = False
        time.sleep(0.05)
        self._output(r, g, b, brightness)

    def breathing(self, r, g, b, period=3.0):
        self._breathing = True
        if self._breath_thread and self._breath_thread.is_alive():
            return
        self._breath_thread = threading.Thread(
            target=self._breath_loop, args=(r, g, b, period), daemon=True
        )
        self._breath_thread.start()

    def rainbow(self, period=5.0):
        self._breathing = True
        if self._breath_thread and self._breath_thread.is_alive():
            return
        self._breath_thread = threading.Thread(
            target=self._rainbow_loop, args=(period,), daemon=True
        )
        self._breath_thread.start()

    def off(self):
        self._breathing = False
        time.sleep(0.05)
        self._output(0, 0, 0, 0)

    def full_on(self):
        self._breathing = False
        time.sleep(0.05)
        self._output(255, 255, 255, 1.0)

    def _breath_loop(self, r, g, b, period):
        while self._breathing:
            for i in range(60):
                if not self._breathing:
                    return
                t = i / 60.0
                v = 0.2 + 0.8 * (0.5 + 0.5 * np.sin(2 * np.pi * t - np.pi / 2))
                self._output(r, g, b, v)
                time.sleep(period / 60.0)

    def _rainbow_loop(self, period):
        while self._breathing:
            for i in range(120):
                if not self._breathing:
                    return
                t = i / 120.0
                r = int(128 + 127 * np.sin(2 * np.pi * t))
                g = int(128 + 127 * np.sin(2 * np.pi * t + 2.094))
                b = int(128 + 127 * np.sin(2 * np.pi * t + 4.189))
                self._output(r, g, b, 0.8)
                time.sleep(period / 120.0)

    def _output(self, r, g, b, brightness):
        rv = int(r * brightness)
        gv = int(g * brightness)
        bv = int(b * brightness)

        if self.simulate:
            print(f"\r  💡 RGB({rv},{gv},{bv}) bri={brightness:.2f}    ", end="")
            return

        if self.led_type == "ws2812" and self._ws_strip:
            from rpi_ws281x import Color
            c = Color(rv, gv, bv)
            for i in range(self._ws_strip.numPixels()):
                self._ws_strip.setPixelColor(i, c)
            self._ws_strip.show()
        elif self._pwm_ok:
            for i, chip in enumerate(self.pwm_chips):
                val = [rv, gv, bv][i]
                duty = int(self.PWM_PERIOD * val / 255.0)
                try:
                    p = f"/sys/class/pwm/pwmchip{chip}/pwm0/duty_cycle"
                    with open(p, 'w') as f:
                        f.write(str(duty))
                except Exception:
                    pass

        print(f"\r  💡 RGB({rv},{gv},{bv}) bri={brightness:.2f}    ", end="")


# ============================================================
# 2. 音乐播放器
# ============================================================
class MusicPlayer:
    """
    mpg123 播 MP3, aplay 播 WAV
    安装: apt install alsa-utils mpg123
    """

    FILES = {
        "soothe": os.path.join(MUSIC_DIR, "soothe.mp3"),
        "happy": os.path.join(MUSIC_DIR, "happy.mp3"),
        "lullaby": os.path.join(MUSIC_DIR, "lullaby.mp3"),
    }

    def __init__(self, simulate=False):
        self.simulate = simulate
        self._playing = None
        self._process = None
        self._stop = threading.Event()

    def play(self, music_type, loop=True):
        if self._playing == music_type:
            return
        self.stop()
        self._playing = music_type
        self._stop.clear()
        fp = self.FILES.get(music_type, "")
        if not fp or not os.path.exists(fp):
            print(f"  ⚠️ 音乐不存在: {fp}")
            self._playing = None
            return
        threading.Thread(target=self._loop, args=(fp, loop), daemon=True).start()

    def stop(self):
        self._stop.set()
        if self._process and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._process.kill()
            self._process = None
        self._playing = None

    @property
    def is_playing(self):
        return self._playing is not None

    def _loop(self, fp, loop):
        while not self._stop.is_set():
            if self.simulate:
                print(f"  🎵 {os.path.basename(fp)}")
                self._stop.wait(10)
                if not loop:
                    break
                continue
            try:
                cmd = ['mpg123', '-q', fp] if fp.endswith('.mp3') else ['aplay', '-q', fp]
                self._process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self._process.wait()
            except FileNotFoundError:
                print("  ⚠️ 安装: apt install alsa-utils mpg123")
                break
            if not loop:
                break
            if self._stop.is_set():
                break
            time.sleep(0.5)


# ============================================================
# 3. 声音检测器 (RKNN)
# ============================================================
class AudioDetector:
    """
    输入: [1, 24000] float32 原始音频
    输出: [baby_cry, laugh, noise, silence]
    """

    CLASS_NAMES = ['baby_cry', 'laugh', 'noise', 'silence']
    SAMPLE_RATE = 16000
    DURATION = 1.5
    TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)
    CHUNK_SAMPLES = int(SAMPLE_RATE * 0.5)
    VOLUME_THRESHOLD = 0.03

    def __init__(self, model_path=None, simulate=False):
        self.model_path = model_path or os.path.join(MODEL_DIR, "cry_detect_e2e_sim.rknn")
        self.simulate = simulate
        self._session = None
        self.history = []

    def load(self):
        if self.simulate:
            print("✅ 声音模型(模拟)")
            return True
        try:
            from rknnlite.api import RKNNLite
            self._session = RKNNLite()
            ret = self._session.load_rknn(self.model_path)
            if ret != 0:
                raise RuntimeError(f"加载失败: {ret}")
            ret = self._session.init_runtime()
            if ret != 0:
                raise RuntimeError(f"初始化失败: {ret}")
            print("✅ 声音模型加载成功")
            return True
        except Exception as e:
            print(f"⚠️ 声音模型失败，模拟模式: {e}")
            self.simulate = True
            return True

    def detect(self, audio_buffer):
        if np.abs(audio_buffer).max() < self.VOLUME_THRESHOLD:
            self.history.clear()
            return DetectionResult("silence", 1.0)

        if self.simulate:
            return DetectionResult(['baby_cry', 'laugh', 'noise', 'silence'][np.random.randint(4)], 0.6)

        inp = audio_buffer.reshape(1, self.TARGET_SAMPLES).astype(np.float32)
        out = self._session.inference([inp])
        logits = out[0].flatten()
        e = np.exp(logits - np.max(logits))
        probs = e / e.sum()
        idx = int(probs.argmax())
        result = DetectionResult(self.CLASS_NAMES[idx], float(probs[idx]))

        self.history.append(result.label)
        if len(self.history) > 3:
            self.history.pop(0)
        vote = Counter(self.history).most_common(1)[0][0]
        vc = max(probs[i] for i, n in enumerate(self.CLASS_NAMES) if n == vote)
        return DetectionResult(vote, vc)


# ============================================================
# 4. 视觉检测器 (RKNN) - 同学提供
# ============================================================
class VisionDetector:
    """
    输入: 人脸图像帧
    输出: [cry, laugh, neutral]
    """

    CLASS_NAMES = ['cry', 'laugh', 'neutral']

    def __init__(self, model_path=None, simulate=False):
        self.model_path = model_path or os.path.join(MODEL_DIR, "face_expression.rknn")
        self.simulate = simulate
        self._session = None

    def load(self):
        if self.simulate:
            print("✅ 视觉模型(模拟)")
            return True
        try:
            from rknnlite.api import RKNNLite
            self._session = RKNNLite()
            ret = self._session.load_rknn(self.model_path)
            if ret != 0:
                raise RuntimeError(f"加载失败: {ret}")
            ret = self._session.init_runtime()
            if ret != 0:
                raise RuntimeError(f"初始化失败: {ret}")
            print("✅ 视觉模型加载成功")
            return True
        except Exception as e:
            print(f"⚠️ 视觉模型失败，模拟模式: {e}")
            self.simulate = True
            return True

    def detect(self, frame):
        if frame is None:
            return DetectionResult("neutral", 0.5)
        if self.simulate:
            return DetectionResult("neutral", 0.6)
        out = self._session.inference([frame])
        logits = out[0].flatten()
        e = np.exp(logits - np.max(logits))
        probs = e / e.sum()
        idx = int(probs.argmax())
        return DetectionResult(self.CLASS_NAMES[idx], float(probs[idx]))


# ============================================================
# 5. 语音命令识别 (Vosk)
# ============================================================
class VoiceCommand:
    """
    Vosk 离线中文语音识别
    模型: vosk-model-small-cn-0.22 (50MB)
    下载: https://alphacephei.com/vosk/models
    """

    COMMANDS = {
        "安抚": "soothe", "安抚模式": "soothe",
        "照明": "light_on", "一键照明": "light_on", "开灯": "light_on",
        "关灯": "light_off", "关": "light_off",
        "退出": "exit_soothe", "退出安抚": "exit_soothe",
        "停止": "stop_music", "停止音乐": "stop_music",
    }

    def __init__(self, model_dir=None, simulate=False):
        self.model_dir = model_dir or VOSK_MODEL_DIR
        self.simulate = simulate
        self._model = None
        self._rec = None

    def load(self):
        if self.simulate:
            print("✅ 语音识别(模拟)")
            return True
        try:
            import vosk
            if not os.path.exists(self.model_dir):
                print(f"⚠️ Vosk 模型不存在: {self.model_dir}")
                self.simulate = True
                return True
            self._model = vosk.Model(self.model_dir)
            self._rec = vosk.KaldiRecognizer(self._model, 16000)
            print("✅ 语音识别加载成功")
            return True
        except ImportError:
            print("⚠️ pip install vosk")
            self.simulate = True
            return True

    def process_audio(self, audio_bytes):
        if self.simulate or not self._rec:
            return None
        if self._rec.AcceptWaveform(audio_bytes):
            text = json.loads(self._rec.Result()).get('text', '')
            if text:
                return self._match(text)
        else:
            text = json.loads(self._rec.PartialResult()).get('partial', '')
            if text:
                cmd = self._match(text)
                if cmd:
                    self._rec.Reset()
                return cmd
        return None

    def _match(self, text):
        for kw, cmd in self.COMMANDS.items():
            if kw in text:
                print(f"  🎤 '{text}' -> {cmd}")
                return cmd
        return None


# ============================================================
# 6. 融合决策
# ============================================================
class FusionDecision:
    """
    声音+视觉 -> 决策

    声音哭+视觉哭 -> 哭(95%)
    声音笑+视觉笑 -> 笑(95%)
    声音哭+视觉笑 -> 不确定偏哭(60%)
    声音笑+视觉哭 -> 不确定偏笑(60%)
    只有一方哭   -> 可能哭(70-75%)
    只有一方笑   -> 可能笑(65-70%)
    其他         -> 安静(80%)
    """

    @staticmethod
    def decide(audio: DetectionResult, vision: DetectionResult):
        ac = audio.label == 'baby_cry'
        al = audio.label == 'laugh'
        vc = vision.label == 'cry'
        vl = vision.label == 'laugh'

        if ac and vc: return "crying", 0.95
        if al and vl: return "happy", 0.95
        if ac and vl: return "uncertain_cry", 0.6
        if al and vc: return "uncertain_happy", 0.6
        if ac: return "crying", 0.75
        if vc: return "crying", 0.7
        if al: return "happy", 0.7
        if vl: return "happy", 0.65
        return "calm", 0.8


# ============================================================
# 7. 主控制系统
# ============================================================
class BabySootheSystem:
    """
    婴儿安抚系统

    主逻辑:
      1. 板子启动 → 待机，只听语音命令
      2. "一键照明" → LED全亮，等"关灯"
      3. "安抚模式" → 启动视觉+声音模型检测
         - 检测到哭 → 暖橙呼吸灯 + 安抚音乐
         - 检测到笑 → 彩虹灯 + 儿歌
         - 安静     → 暗白灯，继续检测
      4. "退出安抚" → 停止模型，回到待机
    """

    def __init__(self, simulate=False, led_type="pwm"):
        self.state = State.STANDBY
        self.led = LEDController(led_type=led_type, simulate=simulate)
        self.music = MusicPlayer(simulate=simulate)
        self.audio_det = AudioDetector(simulate=simulate)
        self.vision_det = VisionDetector(simulate=simulate)
        self.voice_cmd = VoiceCommand(simulate=simulate)
        self.fusion = FusionDecision()
        self._running = False
        self._calm_count = 0

    def start(self):
        print("=" * 50)
        print("  🍼 婴儿安抚系统启动")
        print("=" * 50)

        self.audio_det.load()
        self.vision_det.load()
        self.voice_cmd.load()

        self._running = True
        self.led.off()
        self._print_status()

        is_sim = self.audio_det.simulate and self.vision_det.simulate and self.voice_cmd.simulate
        if is_sim:
            self._sim_loop()
        else:
            self._real_loop()

    def stop(self):
        self._running = False
        self.led.off()
        self.music.stop()
        print("\n系统已停止")

    def _print_status(self):
        print()
        print(f"  当前状态: {self.state.value}")
        if self.state == State.STANDBY:
            print("  📡 等待语音命令: '一键照明' / '安抚模式'")
        elif self.state == State.LIGHT_ON:
            print("  💡 照明中，说 '关灯' 关闭")
        elif self.state == State.SOOTHE:
            print("  🔍 安抚模式 - 视觉+声音模型运行中")
        elif self.state == State.CRYING:
            print("  😭 哭泣安抚 - 暖橙呼吸灯 + 安抚音乐")
        elif self.state == State.HAPPY:
            print("  😊 开心状态 - 彩虹灯 + 儿歌")

    def _switch(self, new_state):
        if self.state == new_state:
            return
        print(f"\n  🔄 {self.state.value} → {new_state.value}")
        self.state = new_state
        self._calm_count = 0

        if new_state == State.STANDBY:
            self.led.off()
            self.music.stop()
        elif new_state == State.LIGHT_ON:
            self.led.full_on()
            self.music.stop()
        elif new_state == State.SOOTHE:
            self.led.set_color(200, 200, 255, 0.3)
            self.music.stop()
        elif new_state == State.CRYING:
            self.led.breathing(255, 140, 0, period=3.0)
            self.music.play("soothe")
        elif new_state == State.HAPPY:
            self.led.rainbow(period=5.0)
            self.music.play("happy")

        self._print_status()

    # ---- 语音命令处理 ----
    def _handle_voice_cmd(self, cmd):
        if cmd is None:
            return

        if self.state == State.STANDBY:
            if cmd == "light_on":
                self._switch(State.LIGHT_ON)
            elif cmd == "soothe":
                self._switch(State.SOOTHE)

        elif self.state == State.LIGHT_ON:
            if cmd == "light_off":
                self._switch(State.STANDBY)
            elif cmd == "soothe":
                self._switch(State.SOOTHE)

        elif self.state in (State.SOOTHE, State.CRYING, State.HAPPY):
            if cmd == "exit_soothe":
                self._switch(State.STANDBY)
            elif cmd == "light_on":
                self._switch(State.LIGHT_ON)
            elif cmd == "stop_music":
                self.music.stop()

    # ---- 安抚模式: 检测哭笑 ----
    def _detect_and_decide(self, audio_buffer):
        if self.state not in (State.SOOTHE, State.CRYING, State.HAPPY):
            return

        audio_result = self.audio_det.detect(audio_buffer)
        vision_result = self.vision_det.detect(None)
        decision, conf = self.fusion.decide(audio_result, vision_result)

        print(f"  🎯 声音={audio_result.label} 视觉={vision_result.label} → {decision} ({conf:.0%})")

        if self.state == State.SOOTHE:
            if decision == "crying" and conf > 0.6:
                self._switch(State.CRYING)
            elif decision == "happy" and conf > 0.6:
                self._switch(State.HAPPY)
            elif decision == "uncertain_cry" and conf > 0.5:
                self.led.breathing(255, 200, 100, period=4.0)
                if not self.music.is_playing:
                    self.music.play("lullaby")
            elif decision == "uncertain_happy" and conf > 0.5:
                self.led.set_color(100, 200, 255, 0.5)
            elif decision == "calm":
                self.led.set_color(200, 200, 255, 0.2)
                self.music.stop()

        elif self.state == State.CRYING:
            if decision == "happy" and conf > 0.7:
                self._switch(State.HAPPY)
            elif decision == "calm":
                self._calm_count += 1
                if self._calm_count > 6:
                    self._switch(State.SOOTHE)
            else:
                self._calm_count = 0

        elif self.state == State.HAPPY:
            if decision == "crying" and conf > 0.7:
                self._switch(State.CRYING)
            elif decision == "calm":
                self._calm_count += 1
                if self._calm_count > 6:
                    self._switch(State.SOOTHE)
            else:
                self._calm_count = 0

    # ---- 真实模式: 麦克风输入 ----
    def _real_loop(self):
        audio_buffer = np.zeros(self.audio_det.TARGET_SAMPLES, dtype=np.float32)
        SR = self.audio_det.SAMPLE_RATE
        CS = self.audio_det.CHUNK_SAMPLES

        try:
            import sounddevice as sd

            def callback(indata, frames, t, status):
                chunk = indata[:, 0].copy().astype(np.float32)
                audio_buffer[:-len(chunk)] = audio_buffer[len(chunk):]
                audio_buffer[-len(chunk):] = chunk

            with sd.InputStream(samplerate=SR, channels=1,
                                blocksize=CS, dtype='float32', callback=callback):
                while self._running:
                    time.sleep(0.5)
                    voice_cmd = self.voice_cmd.process_audio(
                        (audio_buffer * 32768).astype(np.int16).tobytes()
                    )
                    self._handle_voice_cmd(voice_cmd)
                    self._detect_and_decide(audio_buffer)
        except KeyboardInterrupt:
            self.stop()

    # ---- 模拟模式: 键盘输入 ----
    def _sim_loop(self):
        print()
        print("  🎮 模拟模式 - 键盘控制:")
        print("  ─────────────────────────────")
        print("  语音命令:")
        print("    1 = 安抚模式    2 = 一键照明")
        print("    3 = 关灯        4 = 退出安抚")
        print("    5 = 停止音乐")
        print("  模拟检测(安抚模式下):")
        print("    c = 检测到哭声  l = 检测到笑声")
        print("    n = 安静        q = 退出")
        print("  ─────────────────────────────")
        print()

        while self._running:
            try:
                key = input("  > ").strip().lower()
            except (KeyboardInterrupt, EOFError):
                self.stop()
                return

            if not key:
                continue

            if key == 'q':
                self.stop()
                return

            voice_cmds = {'1': 'soothe', '2': 'light_on', '3': 'light_off',
                          '4': 'exit_soothe', '5': 'stop_music'}
            sim_sounds = {
                'c': DetectionResult('baby_cry', 0.9),
                'l': DetectionResult('laugh', 0.85),
                'n': DetectionResult('silence', 0.8),
            }

            if key in voice_cmds:
                self._handle_voice_cmd(voice_cmds[key])
            elif key in sim_sounds:
                if self.state in (State.SOOTHE, State.CRYING, State.HAPPY):
                    sound = sim_sounds[key]
                    vision = DetectionResult('neutral', 0.5)
                    decision, conf = self.fusion.decide(sound, vision)
                    print(f"  🎯 声音={sound.label} 视觉=neutral → {decision} ({conf:.0%})")
                    self._apply_sim_decision(decision, conf)
                else:
                    print("  ⚠️ 当前不在安抚模式，先输入 1 进入安抚模式")
            else:
                print("  ❓ 未知指令")

    def _apply_sim_decision(self, decision, conf):
        if self.state == State.SOOTHE:
            if decision == "crying" and conf > 0.6:
                self._switch(State.CRYING)
            elif decision == "happy" and conf > 0.6:
                self._switch(State.HAPPY)
            elif decision == "uncertain_cry" and conf > 0.5:
                self.led.breathing(255, 200, 100, period=4.0)
            elif decision == "uncertain_happy" and conf > 0.5:
                self.led.set_color(100, 200, 255, 0.5)
            elif decision == "calm":
                self.led.set_color(200, 200, 255, 0.2)
                self.music.stop()
        elif self.state == State.CRYING:
            if decision == "happy" and conf > 0.7:
                self._switch(State.HAPPY)
            elif decision == "calm":
                self._calm_count += 1
                if self._calm_count > 3:
                    self._switch(State.SOOTHE)
            else:
                self._calm_count = 0
        elif self.state == State.HAPPY:
            if decision == "crying" and conf > 0.7:
                self._switch(State.CRYING)
            elif decision == "calm":
                self._calm_count += 1
                if self._calm_count > 3:
                    self._switch(State.SOOTHE)
            else:
                self._calm_count = 0


# ============================================================
# 启动
# ============================================================
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='婴儿安抚系统')
    parser.add_argument('--simulate', action='store_true', help='模拟模式')
    parser.add_argument('--led', type=str, default='pwm', choices=['pwm', 'ws2812'], help='LED类型')
    args = parser.parse_args()

    system = BabySootheSystem(simulate=args.simulate, led_type=args.led)
    try:
        system.start()
    except KeyboardInterrupt:
        system.stop()