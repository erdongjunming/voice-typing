import os, glob, sysconfig, time
_sp = sysconfig.get_paths()["purelib"]
for _d in glob.glob(os.path.join(_sp, "nvidia", "*", "bin")):
    os.add_dll_directory(_d)
from faster_whisper import WhisperModel

model_path = r"C:\Users\CJM\voice-typing\models\faster-whisper-large-v3"
audio = r"C:\Users\CJM\voice-typing\test_zh.wav"

for ct in ["float16", "int8_float16"]:
    try:
        m = WhisperModel(model_path, device="cuda", compute_type=ct)
        m.transcribe(audio, language="zh", beam_size=5, vad_filter=False)  # warm-up
        t0 = time.time()
        segs, info = m.transcribe(audio, language="zh", beam_size=5, vad_filter=False)
        text = "".join(s.text for s in segs).strip()
        print(f"{ct}: {time.time()-t0:.2f}s -> {text}")
    except Exception as e:
        print(f"{ct}: 失败 -> {e}")
