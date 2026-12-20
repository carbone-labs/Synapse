@echo off
setlocal
pushd "%~dp0" || exit /b 1
".venv\Scripts\python.exe" watch3d.py --run models/learning_progress --only 10 20 30 40 --no-test || goto fail
popd
pause
exit /b 0
:fail
echo Failed. Check the message above.
popd
pause
exit /b 1
