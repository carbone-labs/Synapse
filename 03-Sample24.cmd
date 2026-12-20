@echo off
setlocal
pushd "%~dp0" || exit /b 1
".venv\Scripts\python.exe" video.py --run models/learning_progress --stages 10 --robots 24 --seed 4242 --size 360x640 --fps 10 --seconds 4 --out runs/sample24.mp4 || goto fail
popd
pause
exit /b 0
:fail
echo Failed. Check the message above.
popd
pause
exit /b 1
