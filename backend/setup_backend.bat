@echo off
setlocal

cd /d "%~dp0"
if not exist ".venv-phase1\Scripts\python.exe" (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3.10-64 -m venv .venv-phase1
    ) else if exist "C:\Python310\python.exe" (
        "C:\Python310\python.exe" -m venv .venv-phase1
    ) else (
        echo Python 3.10 64-bit was not found.
        echo Install Python 3.10 64-bit with the Python launcher, then run setup again.
        exit /b 1
    )
    if errorlevel 1 exit /b 1
)

".venv-phase1\Scripts\python.exe" -m pip install --upgrade pip
".venv-phase1\Scripts\python.exe" -m pip install -r requirements.txt

if not exist "models" mkdir "models"
if not exist "models\efficientdet_lite0.tflite" (
    where curl >nul 2>nul
    if not errorlevel 1 (
        echo Downloading optional EfficientDet Lite0 object detector model...
        curl.exe -L --fail --silent --show-error ^
            "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/1/efficientdet_lite0.tflite" ^
            -o "models\efficientdet_lite0.tflite"
        if errorlevel 1 (
            echo Object detector download failed; SOMA will continue without room-object detection.
        )
    )
)
if not exist "models\en_US-amy-low.onnx" (
    echo Downloading offline Piper TTS voice en_US-amy-low...
    ".venv-phase1\Scripts\python.exe" -m piper_tts.download_voices --download-dir models en_US-amy-low
    if errorlevel 1 (
        echo Piper voice download failed; SOMA will use procedural prosody fallback.
    )
)
exit /b %errorlevel%
