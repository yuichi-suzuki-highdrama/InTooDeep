@echo off
setlocal EnableExtensions
pushd "%~dp0" || exit /b 1
where nvcc >nul 2>&1 || (echo CUDA Toolkit nvcc is required. & goto fail)
where cl >nul 2>&1 && goto build
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto nohost
for /f "tokens=*" %%i in ('"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "VSDIR=%%i"
if not defined VSDIR goto nohost
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || goto fail
:build
if not defined ARCH set "ARCH=native"
set "FLAGS=-O3 -std=c++20 --expt-relaxed-constexpr -arch=%ARCH% -Xcompiler=/utf-8"
nvcc %FLAGS% epca_train.cu -o epca_train.exe -lcublas -lcusolver || goto fail
nvcc %FLAGS% test_epca.cu -o test_epca.exe -lcublas -lcusolver || goto fail
.\epca_train.exe --grad-check || goto fail
.\test_epca.exe || goto fail
popd
exit /b 0
:nohost
echo Install the MSVC x64 C++ build tools or use a Developer Command Prompt.
:fail
popd
exit /b 1
