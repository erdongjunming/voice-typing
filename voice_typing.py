# -*- coding: utf-8 -*-
"""
离线语音输入工具
按住热键(F8)说话 -> 松开 -> GPU 转写 -> 自动粘贴到当前光标处
纯本地运行，断网可用。
"""
import os, glob, sysconfig
import threading
import queue
import time
import sys

# 注册 NVIDIA cuBLAS/cuDNN DLL 目录，供 ctranslate2 GPU 推理使用
_sp = sysconfig.get_paths()["purelib"]
for _d in glob.glob(os.path.join(_sp, "nvidia", "*", "bin")):
    os.add_dll_directory(_d)

import numpy as np
import sounddevice as sd
import keyboard
import pyperclip
from faster_whisper import WhisperModel

# ===== 可配置项 =====
MODEL_PATH = r"C:\Users\CJM\voice-typing\models\faster-whisper-large-v3"
HOTKEY = "right ctrl"   # 按住说话的热键
SAMPLE_RATE = 16000
MIN_SECONDS = 0.3       # 短于此长度的录音直接忽略(防误触)
# =====================

print("加载模型 (GPU, float16)...", flush=True)
model = WhisperModel(MODEL_PATH, device="cuda", compute_type="float16")
print("模型加载完成", flush=True)

# warm-up：触发 CUDA 初始化，避免首次按热键时的冷启动延迟
print("预热 GPU...", flush=True)
_warm = (0.01 * np.sin(2 * np.pi * 440 * np.arange(SAMPLE_RATE * 3) / SAMPLE_RATE)).astype("float32")
model.transcribe(_warm, language="zh", beam_size=5, vad_filter=False)
print("预热完成", flush=True)

audio_q = queue.Queue()
recording = False
lock = threading.Lock()


def audio_callback(indata, frames, time_info, status):
    global recording
    if recording:
        audio_q.put(indata.copy())


stream = sd.InputStream(
    samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=audio_callback
)
stream.start()


def on_press(e):
    global recording
    if recording:
        return
    with lock:
        while not audio_q.empty():
            audio_q.get()
    recording = True


def on_release(e):
    global recording
    if not recording:
        return
    recording = False
    threading.Thread(target=transcribe_and_paste, daemon=True).start()


def transcribe_and_paste():
    chunks = []
    while not audio_q.empty():
        chunks.append(audio_q.get())
    if not chunks:
        return
    audio = np.concatenate(chunks, axis=0).flatten()
    if audio.shape[0] < SAMPLE_RATE * MIN_SECONDS:
        return
    t0 = time.time()
    segments, info = model.transcribe(
        audio, language="zh", beam_size=5, vad_filter=False
    )
    text = "".join(s.text for s in segments).strip()
    dt = time.time() - t0
    if text:
        print(f"[{dt:.2f}s] {text}", flush=True)
        try:
            pyperclip.copy(text)
            keyboard.press_and_release("ctrl+v")
        except Exception as exc:
            print(f"粘贴失败(文字已打印在上方，可手动复制): {exc}", flush=True)


keyboard.on_press_key(HOTKEY, on_press)
keyboard.on_release_key(HOTKEY, on_release)

print(f"就绪：按住 {HOTKEY.upper()} 说话，松开自动输入。Ctrl+C 退出。", flush=True)
try:
    keyboard.wait()
except KeyboardInterrupt:
    pass
finally:
    stream.stop()
    stream.close()
    print("已退出", flush=True)
