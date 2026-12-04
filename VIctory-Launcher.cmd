@echo off
rem The launcher window for VIctory-NVIDIA (scripts\launcher-gui.ps1): modes, this PC's readiness, the settings
rem file, the report and the guides in one window. ASCII only. PLAY_FRAMEGEN.cmd, PLAY_16GB.cmd and REPORT.cmd
rem still work as before; the window starts them.
rem   VIctory-Launcher.cmd            the window
rem   VIctory-Launcher.cmd selftest   builds the window and checks it without showing it or starting the game
setlocal
set "PS1=%~dp0scripts\launcher-gui.ps1"
set "PSH=powershell"
where pwsh >nul 2>nul && set "PSH=pwsh"
if not exist "%PS1%" (
  echo Not found: "%PS1%"
  echo.
  echo If you started this from inside the zip: close this window and extract the WHOLE zip first.
  echo Right-click the zip, choose Extract All, then start VIctory-Launcher.cmd from the extracted folder.
  pause
  exit /b 1
)
if /i "%~1"=="selftest" (
  %PSH% -NoProfile -ExecutionPolicy Bypass -STA -File "%PS1%" -SelfTest
  pause
  exit /b
)
rem Its own hidden PowerShell (minimized until it hides itself): this window closes at once, and a terminal it was
rem typed in is never hidden.
start "VIctory-NVIDIA launcher" /min %PSH% -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -STA -File "%PS1%"
exit /b 0
