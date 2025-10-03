@echo off
echo ========================================
echo Activating TTS Environment
echo ========================================
call venv_tts\Scripts\activate.bat
echo.
echo Environment activated!
echo.
echo Python version:
python --version
echo.
echo To test the setup, run:
echo   python recipes/ljspeech/vits_single_speaker_optimized/demo.py --help
echo.
echo To start training:
echo   python recipes/ljspeech/vits_single_speaker_optimized/train_vits_optimized.py
echo.
cmd /k