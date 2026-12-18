import os, glob, sysconfig, time

# 注册 NVIDIA cuBLAS/cuDNN DLL 目录，供 ctranslate2 GPU 推理使用
_sp = sysconfig.get_paths()["purelib"]
for _d in glob.glob(os.path.join(_sp, "nvidia", "*", "bin")):
    os.add_dll_directory(_d)

from faster_whisper import WhisperModel

model_path = r"C:\Users\CJM\voice-typing\models\faster-whisper-medium"
audio = r"C:\Users\CJM\voice-typing\test_zh.wav"

print("加载本地模型 (GPU, int8)...")
t0 = time.time()
model = WhisperModel(model_path, device="cuda", compute_type="int8_float16")
print(f"模型加载完成，耗时 {time.time()-t0:.1f}s")

print("开始转写...")
t1 = time.time()
segments, info = model.transcribe(audio, language="zh", beam_size=5, vad_filter=True)
text = "".join(s.text for s in segments)
print(f"转写耗时 {time.time()-t1:.2f}s")
print("识别结果:", text)
