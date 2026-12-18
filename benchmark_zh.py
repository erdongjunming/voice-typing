import os, glob, sysconfig, time
_sp = sysconfig.get_paths()["purelib"]
for _d in glob.glob(os.path.join(_sp, "nvidia", "*", "bin")):
    os.add_dll_directory(_d)
from faster_whisper import WhisperModel

model = WhisperModel(
    r"C:\Users\CJM\voice-typing\models\faster-whisper-medium",
    device="cuda", compute_type="int8_float16",
)
audio = r"C:\Users\CJM\voice-typing\test_zh.wav"

for bs in [5, 1]:
    model.transcribe(audio, language="zh", beam_size=bs, vad_filter=False)  # warm-up
    t0 = time.time()
    segments, info = model.transcribe(audio, language="zh", beam_size=bs, vad_filter=False)
    text = "".join(s.text for s in segments).strip()
    print(f"beam_size={bs}  耗时 {time.time()-t0:.2f}s  -> {text}")
