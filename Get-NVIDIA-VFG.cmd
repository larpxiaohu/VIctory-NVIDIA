@echo off
rem Downloads the official NVIDIA Video Effects (VFG) runtime files (nvidia-vfx 0.2.0.0, about 210 MB)
rem into nvidia-sdk\vfg in this folder. Run it once if you want to try optional NVIDIA VFG frame generation.
rem They are NVIDIA's files under NVIDIA's licences, which are saved beside them; this repository does
rem not contain them. Without them the game runs normally with DLSS Frame Generation (default) or FSR 3.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\get-nvidia-vfg.ps1" %*
echo.
pause
