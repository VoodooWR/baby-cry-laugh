"""
Cry/Laugh Detection - Lightweight (no torch/torchaudio needed)
Dependencies: pip install onnxruntime sounddevice numpy
"""
import os
import sys
import time
import argparse
import numpy as np
from collections import Counter

try:
    import onnxruntime as ort
except ImportError:
    print('Please install: pip install onnxruntime')
    sys.exit(1)

try:
    import sounddevice as sd
except ImportError:
    print('Please install: pip install sounddevice')
    sys.exit(1)

SAMPLE_RATE = 16000
DURATION = 3
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)
CHUNK_DURATION = 0.5
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)
VOLUME_THRESHOLD = 0.01
VOTE_WINDOW = 5
STABLE_FRAMES = 3

CLASS_NAMES = ['baby_cry', 'laugh', 'noise', 'silence']
LABEL_EN = {'baby_cry': 'CRY', 'laugh': 'LAUGH', 'noise': 'NOISE', 'silence': 'SILENCE'}


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


def main():
    parser = argparse.ArgumentParser(description='Cry/Laugh Detection')
    parser.add_argument('--model', type=str, default=None)
    parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = args.model or os.path.join(script_dir, 'cry_detect_e2e_sim.onnx')

    if not os.path.exists(model_path):
        model_path = os.path.join(script_dir, 'models', 'cry_detect_e2e_sim.onnx')
    if not os.path.exists(model_path):
        print(f'Model not found: {model_path}')
        sys.exit(1)

    print(f'Model: {model_path}')
    print('Loading model...')
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    print(f'Input: {input_name} {session.get_inputs()[0].shape}')
    print('Model loaded!')

    print('=' * 50)
    print('Cry/Laugh Detection Started (Ctrl+C to quit)')
    print('=' * 50)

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

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                        blocksize=CHUNK_SAMPLES, dtype='float32', callback=callback):
        try:
            while True:
                time.sleep(CHUNK_DURATION)

                vol = np.abs(audio_buffer).max()
                if vol < VOLUME_THRESHOLD:
                    history.clear()
                    stable_label = None
                    stable_count = 0
                    print('\r' + ' ' * 80, end='')
                    print(f'\r--- SILENCE (vol={vol:.4f})', end='')
                    continue

                audio_input = audio_buffer.reshape(1, TARGET_SAMPLES).astype(np.float32)
                logits = session.run(None, {input_name: audio_input})[0][0]
                probs = softmax(logits)
                pred_idx = int(probs.argmax())
                confidence = probs[pred_idx]
                label = CLASS_NAMES[pred_idx]

                history.append((label, confidence))
                if len(history) > VOTE_WINDOW:
                    history.pop(0)

                vote = Counter(h[0] for h in history).most_common(1)[0][0]
                vote_conf = max(c for l, c in history if l == vote)

                if vote == stable_label:
                    stable_count += 1
                else:
                    stable_label = vote
                    stable_count = 1

                display_label = vote if stable_count >= STABLE_FRAMES else stable_label if stable_count > 1 else label
                display_conf = vote_conf if stable_count >= STABLE_FRAMES else confidence

                bars = ' | '.join(f'{CLASS_NAMES[i]}:{probs[i]:.2f}' for i in range(4))
                print('\r' + ' ' * 80, end='')
                en = LABEL_EN.get(display_label, display_label)
                if display_conf >= args.threshold:
                    print(f'\r>> {en} {display_conf:.1%}  [{bars}]', end='')
                else:
                    print(f'\r?? {en} {display_conf:.1%}  [{bars}]', end='')
        except KeyboardInterrupt:
            print('\n\nStopped.')


if __name__ == '__main__':
    main()