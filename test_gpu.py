import os, time
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from faster_whisper import WhisperModel

audio = r"C:\Users\CJM\voice-typing\test_zh.wav"

print("加载模型 medium (GPU, int8)...")
t0 = time.time()
model = WhisperModel("medium", device="cuda", compute_type="int8_float16")
print(f"模型加载完成，耗时 {time.time()-t0:.1f}s")

print("开始转写...")
t1 = time.time()
segments, info = model.transcribe(audio, language="zh", beam_size=5, vad_filter=True)
text = "".join(s.text for s in segments)
dt = time.time() - t1
print(f"转写耗时 {dt:.2f}s")
print("识别结果:", text)
