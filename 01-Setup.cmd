@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
if not exist "vex3d\assets\chassis.stl" (
  if "%~1"=="" (
    echo Supply AXON-Studio.html by dragging it onto 01-Setup.cmd.
    goto fail
  )
  ".venv\Scripts\python.exe" -m vex3d.import_axon "%~f1" || goto fail
)
".venv\Scripts\python.exe" -c "from vex3d.env3d import Vex3DEnv,Config3D; m=Vex3DEnv(Config3D(visual=True)).model; print(m.mesh('chassis').name,m.mesh('field_tile_87898c').name)" || goto fail
echo Ready. Open 02-Live.cmd.
popd
pause
exit /b 0
:fail
echo Failed. Check the message above.
popd
pause
exit /b 1
