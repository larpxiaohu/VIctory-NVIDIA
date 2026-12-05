@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "RAM16=0"
:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="pareto-residency" (
  shift
  goto :parse_args
)
if /i "%~1"=="-Ram16" (
  set "RAM16=1"
  shift
  goto :parse_args
)
echo Usage: Play-VIctory.cmd [pareto-residency] [-Ram16] 1>&2
exit /b 2
:args_done
if not defined VICTORY_GAME_DIR set "VICTORY_GAME_DIR=%~dp0..\GTA6.Xbox.v1.0.2.1"
if not exist "%VICTORY_GAME_DIR%\game_scarlett_master.exe" (
  echo Set VICTORY_GAME_DIR to your own dump folder containing game_scarlett_master.exe. 1>&2
  exit /b 2
)
set "runner=%~dp0victory-3d-rtx-pareto-residency.exe"
if not exist "%runner%" set "runner=%~dp0target\release\victory.exe"
if not exist "%runner%" (
  echo Extract the Windows release or run cargo build --release --locked -p victory. 1>&2
  exit /b 2
)
if not defined VICTORY_AMBIENT_AIR set "VICTORY_AMBIENT_AIR=1.5"
if not defined VICTORY_CACHE_DIR set "VICTORY_CACHE_DIR=%LOCALAPPDATA%\VIctory\cache-pareto"
if not defined VICTORY_TEXTURE_NO_WAIT set "VICTORY_TEXTURE_NO_WAIT=1"
if not defined VICTORY_RELAY set "VICTORY_RELAY=2"
if not defined VICTORY_WIDE_BACK set "VICTORY_WIDE_BACK=1"
if not defined VICTORY_CARD_REHASH_RUNS set "VICTORY_CARD_REHASH_RUNS=1"
if not defined VICTORY_JOIN_COPIES set "VICTORY_JOIN_COPIES=1"
if not defined VICTORY_INDIRECT_WINDOW set "VICTORY_INDIRECT_WINDOW=1"
if not defined VICTORY_RELAY_COPY set "VICTORY_RELAY_COPY=1"
if not defined VICTORY_CARD_STEPS set "VICTORY_CARD_STEPS=2"
if not defined VICTORY_INDIRECT_BATCH set "VICTORY_INDIRECT_BATCH=2"
if not defined VICTORY_MAP_THREADS set "VICTORY_MAP_THREADS=1"
if not defined VICTORY_CARD_AWAKE set "VICTORY_CARD_AWAKE=0"
rem The card's steps' slots under one hold of the heaps' lock (mode 3: median 34.0 / 36.8 / 34.8 fps base / on / base)
if not defined VICTORY_SLOTS_TOGETHER set "VICTORY_SLOTS_TOGETHER=1"
if not defined VICTORY_SHOW_AFTER set "VICTORY_SHOW_AFTER=1"
if not defined VICTORY_AMBIENT set "VICTORY_AMBIENT=0.8"
if not defined VICTORY_THIN set "VICTORY_THIN=1"
if not defined VICTORY_JOIN_PARTS set "VICTORY_JOIN_PARTS=8"
if not defined VICTORY_UPLOAD_AHEAD set "VICTORY_UPLOAD_AHEAD=1"
if not defined VICTORY_LEVELS_ON_DEMAND set "VICTORY_LEVELS_ON_DEMAND=0"
if not defined VICTORY_CARD_BUFFERS_MIN_KB set "VICTORY_CARD_BUFFERS_MIN_KB=64"
if "%RAM16%"=="1" (
  if not defined VICTORY_TEXTURE_ROOM_PERCENT set "VICTORY_TEXTURE_ROOM_PERCENT=80"
  if not defined VICTORY_TEXTURE_KEEP_FREE_MB set "VICTORY_TEXTURE_KEEP_FREE_MB=512"
  if not defined VICTORY_PIPELINE_WORKERS set "VICTORY_PIPELINE_WORKERS=4"
  if not defined VICTORY_ALLOCATOR_TRIM set "VICTORY_ALLOCATOR_TRIM=1"
  if not defined VICTORY_ALLOCATOR_TRIM_S set "VICTORY_ALLOCATOR_TRIM_S=15"
  if not defined VICTORY_DSTORAGE_STAGING_MB set "VICTORY_DSTORAGE_STAGING_MB=64"
)
if not defined VICTORY_LOG if not defined RUST_LOG set "VICTORY_LOG=warn"
rem A processor without AVX2 is told why, instead of a crash (only exit code 3 stops; no PowerShell or no script: go on).
if not exist "%~dp0scripts\cpu-check.ps1" goto :cpu_checked
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\cpu-check.ps1"
if errorlevel 3 if not errorlevel 4 (pause & exit /b 3)
:cpu_checked
"%runner%" run "%VICTORY_GAME_DIR%\game_scarlett_master.exe" --console series-s --execute
exit /b %errorlevel%
