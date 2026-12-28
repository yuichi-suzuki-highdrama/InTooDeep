@echo off
setlocal EnableExtensions
pushd "%~dp0" || exit /b 1
where cl >nul 2>&1 && goto build
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto nohost
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto nohost
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || goto fail
:build
if not defined EPCA_BUILD_DIR set "EPCA_BUILD_DIR=."
if not exist "%EPCA_BUILD_DIR%" mkdir "%EPCA_BUILD_DIR%" || goto fail
if not defined ARCH set "ARCH=native"
set "FLAGS=-O3 -std=c++20 --expt-relaxed-constexpr -arch=%ARCH% -Xcompiler=/utf-8"
cl /nologo /O2 /EHsc /std:c++20 /utf-8 /TP epca_cue_inventory.cu /Fo"%EPCA_BUILD_DIR%\epca_cue_inventory.obj" /Fe:"%EPCA_BUILD_DIR%\epca_cue_inventory.exe" || goto fail
if /i "%~1"=="--inventory-only" goto done
where nvcc >nul 2>&1 || (echo CUDA Toolkit nvcc is required. & goto fail)
nvcc %FLAGS% epca_train.cu -o "%EPCA_BUILD_DIR%\epca_train.exe" -lcublas -lcusolver || goto fail
nvcc %FLAGS% epca_v5_train.cu -o "%EPCA_BUILD_DIR%\epca_v5_train.exe" -lcublas -lcusolver -lcurand || goto fail
nvcc %FLAGS% test_epca.cu -o "%EPCA_BUILD_DIR%\test_epca.exe" -lcublas -lcusolver || goto fail
"%EPCA_BUILD_DIR%\test_epca.exe" --host-check || goto fail
if /i "%~1"=="--host-only" goto done
"%EPCA_BUILD_DIR%\epca_train.exe" --grad-check || goto fail
"%EPCA_BUILD_DIR%\epca_v5_train.exe" --self-test || goto fail
"%EPCA_BUILD_DIR%\test_epca.exe" || goto fail
:done
popd
exit /b 0
:nohost
echo Install the MSVC x64 C++ build tools or use a Developer Command Prompt.
:fail
popd
exit /b 1
