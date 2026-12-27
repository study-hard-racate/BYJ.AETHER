param(
    [switch]$RunProbe,
    [switch]$SkipDeploy,
    [string]$Configuration = "Release"
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$sourceDir = $root
$buildDir = Join-Path $root "build"
$qtDir = Join-Path $root "third_party\Qt\6.8.3\msvc2022_64"
$openCvDir = Join-Path $root "third_party\opencv\opencv\build"
$vsRoot = $null
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path -LiteralPath $vswhere) {
    $foundVs = & $vswhere -latest -products '*' `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationPath
    if ($LASTEXITCODE -eq 0 -and $foundVs) {
        $vsRoot = ($foundVs | Select-Object -First 1).Trim()
    }
}
if (-not $vsRoot) {
    foreach ($edition in @("Enterprise", "Professional", "Community", "BuildTools")) {
        $candidateRoot = Join-Path $env:ProgramFiles "Microsoft Visual Studio\2022\$edition"
        if (Test-Path -LiteralPath (Join-Path $candidateRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe")) {
            $vsRoot = $candidateRoot
            break
        }
    }
}
if (-not $vsRoot) {
    throw "Visual Studio 2022 with the MSVC x64 toolchain was not found."
}
$cmake = Join-Path $vsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
$ctest = Join-Path $vsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\ctest.exe"

if (-not (Test-Path -LiteralPath $cmake)) {
    throw "CMake from Visual Studio 2022 was not found: $cmake"
}
if (-not (Test-Path -LiteralPath (Join-Path $qtDir "lib\cmake\Qt6\Qt6Config.cmake"))) {
    throw "Qt 6 was not found under: $qtDir"
}
if (-not (Test-Path -LiteralPath (Join-Path $openCvDir "OpenCVConfig.cmake"))) {
    throw "OpenCV was not found under: $openCvDir"
}

& $cmake -S $sourceDir -B $buildDir `
    -G "Visual Studio 17 2022" -A x64 `
    "-DCMAKE_PREFIX_PATH=$qtDir;$openCvDir" `
    "-DOpenCV_DIR=$openCvDir" `
    "-DQt6_DIR=$(Join-Path $qtDir 'lib\cmake\Qt6')" `
    -DBUILD_TESTING=ON
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

& $cmake --build $buildDir --config $Configuration --parallel
if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }

if (-not $SkipDeploy) {
    $deployQt = Join-Path $qtDir "bin\windeployqt.exe"
    $appExe = Join-Path $buildDir "$Configuration\aether_app.exe"
    & $deployQt --release --no-translations --no-system-d3d-compiler --no-opengl-sw $appExe
    if ($LASTEXITCODE -ne 0) { throw "windeployqt failed" }
}

& $ctest --test-dir $buildDir -C $Configuration --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest failed" }

if ($RunProbe) {
    $probe = Join-Path $buildDir "$Configuration\aether_probe.exe"
    & $probe --camera 0 --width 1280 --height 720 --fps 30 --capture-seconds 3 --inference-seconds 6
    if ($LASTEXITCODE -ne 0) { throw "Camera probe failed with exit code $LASTEXITCODE" }
}

Write-Host "Build completed: $buildDir\$Configuration"
