@echo off
setlocal
pushd "%~dp0" || exit /b 1
".venv\Scripts\python.exe" video.py --run models/learning_progress --stages 10 20 30 40 --robots 24 --seed 4242 --size 720x1280 --fps 30 --out runs/demo24.mp4 || goto fail
popd
pause
exit /b 0
:fail
echo Failed. Check the message above.
popd
pause
exit /b 1
