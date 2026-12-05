@echo off
rem One-click GTA VI on Xiaohu: 16 GB RAM profile (Series S, no frame generation, lower memory caps). ASCII only.
rem Tip: double-click Xiaohu-Launcher.cmd for the Xiaohu Launcher window.
rem   PLAY_16GB.cmd          start with the 16 GB RAM profile
rem   PLAY_16GB.cmd check    only show paths and what is ready
rem   PLAY_16GB.cmd report   a short report of the last run (no names or paths), also on the clipboard
setlocal
if not defined VICTORY_REPORT_DETAILS set "VICTORY_REPORT_DETAILS=1"
rem Set only by the F1 menu's restart (crates\victory-gpu\src\host\menu.rs): never by an ordinary start.
set "VICTORY_MENU_RESTART="
rem Written by the F1 menu just before the game ends itself for a restart (crates\victory-gpu\src\host\menu.rs,
rem RESTARTED_MARKER): this window then closes instead of waiting at pause. One left from before never counts.
set "RESTARTED=%LOCALAPPDATA%\victory\menu-restarted.txt"
if exist "%RESTARTED%" del "%RESTARTED%" 2>nul
set "PS1=%~dp0scripts\play-gta6-framegen.ps1"
set "PSH=powershell"
where pwsh >nul 2>nul && set "PSH=pwsh"
if not exist "%PS1%" (
  echo Not found: "%PS1%"
  echo.
  echo If you started this from inside the zip: close this window and extract the WHOLE zip first.
  echo Right-click the zip, choose Extract All, then start PLAY_16GB.cmd from the extracted folder.
  pause
  exit /b 1
)
if /i "%~1"=="report" goto :report
if /i "%~1"=="check" (
  %PSH% -NoProfile -ExecutionPolicy Bypass -File "%PS1%" -Ram16 -Check
  pause
  exit /b 0
)

echo.
%PSH% -NoProfile -ExecutionPolicy Bypass -File "%PS1%" -Ram16
goto :end

:report
%PSH% -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\report.ps1"

:end
if exist "%RESTARTED%" (
  del "%RESTARTED%" 2>nul
  exit /b 0
)
echo.
pause
