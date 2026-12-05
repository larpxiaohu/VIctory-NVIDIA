@echo off
rem Xiaohu run report: a short report of the last run and this PC, to paste for whoever helps you. ASCII only.
rem No user name, computer name or folder paths are in it. Also written to victory-report.txt here and put on
rem the clipboard. The same as PLAY_FRAMEGEN.cmd report, or R at its mode question.
setlocal
if not defined VICTORY_REPORT_DETAILS set "VICTORY_REPORT_DETAILS=1"
set "PS1=%~dp0scripts\report.ps1"
set "PSH=powershell"
where pwsh >nul 2>nul && set "PSH=pwsh"
if not exist "%PS1%" (
  echo Not found: "%PS1%"
  echo.
  echo If you started this from inside the zip: close this window and extract the WHOLE zip first.
  echo Right-click the zip, choose Extract All, then start REPORT.cmd from the extracted folder.
  pause
  exit /b 1
)
%PSH% -NoProfile -ExecutionPolicy Bypass -File "%PS1%"
echo.
pause
