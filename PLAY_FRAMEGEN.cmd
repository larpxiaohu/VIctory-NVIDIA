@echo off
rem One-click GTA VI on Xiaohu (DLSS + frame generation). ASCII only.
rem Tip: double-click Xiaohu-Launcher.cmd for the Xiaohu Launcher window.
rem   PLAY_FRAMEGEN.cmd          menu
rem   PLAY_FRAMEGEN.cmd 1..7     start that mode directly
rem   PLAY_FRAMEGEN.cmd check    only show paths and what is ready
rem   PLAY_FRAMEGEN.cmd preload  preload shaders for current settings without launching the game
rem   PLAY_FRAMEGEN.cmd report   a short report of the last run (no names or paths), also on the clipboard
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
  echo Right-click the zip, choose Extract All, then start PLAY_FRAMEGEN.cmd from the extracted folder.
  pause
  exit /b 1
)
if /i "%~1"=="report" goto :report
if /i "%~1"=="preload" goto :preload
if /i "%~1"=="check" (
  %PSH% -NoProfile -ExecutionPolicy Bypass -File "%PS1%" -Check
  pause
  exit /b 0
)
set "PICK=%~1"
if not "%PICK%"=="" goto :run

echo ================================================
echo   GTA VI - Xiaohu, DLSS + frame generation
echo   (RTX 50: frame generation 4x automatically)
echo   (GUI: double-click Xiaohu-Launcher.cmd)
echo ================================================
echo   1. Series X 1440p + DLSS Quality + frame gen   (sharper, slower)
echo   2. Series X 1440p + DLSS Quality, no frame gen
echo   3. Series S + DLSS/FSR Quality + frame gen     (Recommended, default)
echo   4. Series X 1440p + DLSS Performance + frame gen
echo   5. EXTREME Series S: DLSS Performance + frame gen + big pools + High priority
echo   6. EXTREME Series X: 1440p DLSS Performance + frame gen + big pools + High priority
echo   7. LOW SPEC (8 GB cards): Series S + DLSS Performance + frame gen, less texture memory
echo   R. Report of the last run, to paste for whoever helps you
echo   Q. Quit
echo.
set "PICK="
set /p "PICK=Choose 1-7, R or Q [Enter = 3, Recommended]: "
if "%PICK%"=="" set "PICK=3"
if /i "%PICK%"=="Q" goto :end
if /i "%PICK%"=="R" goto :report
if "%PICK%"=="1" goto :run
if "%PICK%"=="2" goto :run
if "%PICK%"=="3" goto :run
if "%PICK%"=="4" goto :run
if "%PICK%"=="5" goto :run
if "%PICK%"=="6" goto :run
if "%PICK%"=="7" goto :run
echo Invalid choice "%PICK%". Starting default Mode 3 (Recommended).
set "PICK=3"

:run
echo.
%PSH% -NoProfile -ExecutionPolicy Bypass -File "%PS1%" -Mode %PICK%
goto :end

:report
%PSH% -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\report.ps1"
goto :end

:preload
if "%~2"=="" (
  %PSH% -NoProfile -ExecutionPolicy Bypass -File "%PS1%" -PreloadOnly
) else (
  %PSH% -NoProfile -ExecutionPolicy Bypass -File "%PS1%" -Mode %~2 -PreloadOnly
)
set "PRELOAD_RC=%errorlevel%"
echo.
pause
exit /b %PRELOAD_RC%

:end
if exist "%RESTARTED%" (
  del "%RESTARTED%" 2>nul
  exit /b 0
)
echo.
pause
