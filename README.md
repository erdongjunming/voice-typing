# 离线语音输入（Windows）

按住右 Ctrl 说话，松开后自动转文字并粘贴到当前光标处。纯本地运行，断网可用。

## 快速开始

双击 `voice_typing.bat`，等窗口显示「就绪」即可用。

## 使用

1. 光标点到要输入的输入框（微信 / QQ / 浏览器 / 文档等）
2. 按住右 Ctrl 说话
3. 松开右 Ctrl，约 1~2 秒文字自动上屏

## 改热键

编辑 `voice_typing.py` 里的 `HOTKEY` 常量，比如改成 `"f8"`、`"right alt"` 等。
keyboard 库键名参考：https://github.com/boppreh/keyboard

## 技术栈

- faster-whisper（large-v3，GPU float16，中文准确率最高档）+ ctranslate2
- NVIDIA cuBLAS 12.9 + cuDNN 9.24（pip 安装后已复制到 ctranslate2 目录）
- sounddevice 录音 + keyboard 热键 + pyperclip 粘贴
- 模型已离线存在 `models/faster-whisper-large-v3/`（约 3GB）

## 环境排障（换机器 / 重装时）

1. **GPU 推理报 `cublas64_12.dll not found`**：ctranslate2 需要 NVIDIA cuBLAS/cuDNN。
   已用 `uv pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` 安装，并把
   `site-packages/nvidia/*/bin/*.dll` 复制到 `site-packages/ctranslate2/` 目录
   （`os.add_dll_directory` 对 ctranslate2 的 LoadLibrary 不生效，必须复制）。

2. **模型下载**：huggingface_hub 1.x 默认走 xet 协议，和老镜像 hf-mirror 不兼容。
   改用 curl 手动下载模型文件。注意不同尺寸模型文件结构不同：
   - medium 用 `vocabulary.txt`
   - large-v3 用 `vocabulary.json` + `preprocessor_config.json`（无 vocabulary.txt）
   下载前先 `curl https://hf-mirror.com/api/models/<repo>/tree/main` 列文件。

3. **首次推理慢**：CUDA 冷启动约 9 秒，脚本已做预热，启动后即热。
