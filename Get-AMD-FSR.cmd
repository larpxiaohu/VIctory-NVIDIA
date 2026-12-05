@echo off
rem Xiaohu: downloads the AMD FidelityFX SDK files for FSR 3 / FSR 4 frame generation and the FSR 3.1 / FSR 4 upscaler
rem (about 85 MB) from AMD's own GitHub and puts them where the launcher looks for them (amd-sdk\ in this folder).
rem Run it once. They are AMD's files under AMD's licence, which is saved beside them; this repository
rem does not contain them. Used on AMD Radeon RDNA 2/3/3.5/4 cards and for FSR 3 frame generation on older RTX cards.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\get-amd-fsr.ps1" %*
echo.
pause
