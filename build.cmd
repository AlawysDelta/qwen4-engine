@echo off
rem build.cmd            -> build\qwen4.exe
if not defined VSCMD_VER call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0"
if not exist build mkdir build
set FLAGS=/nologo /O2 /arch:AVX512 /std:c17 /utf-8 /W3 /D_CRT_SECURE_NO_WARNINGS /Fobuild\ /MP
cl %FLAGS% src\*.c /Fe:build\qwen4.exe ws2_32.lib
