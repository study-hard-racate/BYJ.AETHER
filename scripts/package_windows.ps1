param(
    [string]$BuildDir = "build",
    [string]$OutputDir = "dist\AETHER-0.3.0-win64",
    [switch]$SkipTests,
    [switch]$NoZip
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$release = Join-Path $root (Join-Path $BuildDir "Release")
if (-not (Test-Path -LiteralPath (Join-Path $release "aether_app.exe"))) {
    throw "Release build not found: $release\aether_app.exe"
}

if (-not $SkipTests) {
    $ctest = Get-Command ctest.exe -ErrorAction SilentlyContinue
    if ($null -eq $ctest) {
        $candidate = $null
        $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
        if (Test-Path -LiteralPath $vswhere) {
            $vsRoot = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
            if ($LASTEXITCODE -eq 0 -and $vsRoot) {
                $candidate = Join-Path $vsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\ctest.exe"
            }
        }
        if ((-not $candidate) -or (-not (Test-Path -LiteralPath $candidate))) {
            throw "ctest.exe was not found. Use a Developer PowerShell or pass -SkipTests only for a non-release smoke package."
        }
        $ctestPath = $candidate
    } else {
        $ctestPath = $ctest.Source
    }
    & $ctestPath --test-dir (Join-Path $root $BuildDir) -C Release --output-on-failure
    if ($LASTEXITCODE -ne 0) { throw "CTest failed; package was not created." }
}

$destination = [IO.Path]::GetFullPath((Join-Path $root $OutputDir))
$distRoot = [IO.Path]::GetFullPath((Join-Path $root "dist"))
if (-not $destination.StartsWith($distRoot, [StringComparison]::OrdinalIgnoreCase) -or
    $destination -eq $distRoot) {
    throw "OutputDir must be a child of the workspace dist directory: $distRoot"
}
if (Test-Path -LiteralPath $destination) {
    Remove-Item -LiteralPath $destination -Recurse -Force
}
New-Item -ItemType Directory -Path $destination | Out-Null

Copy-Item -LiteralPath (Join-Path $release "aether_app.exe") -Destination $destination
Copy-Item -LiteralPath (Join-Path $release "opencv_world4100.dll") -Destination $destination

$qtRuntime = @("Qt6Core.dll", "Qt6Gui.dll", "Qt6Widgets.dll", "Qt6Network.dll", "Qt6Svg.dll")
foreach ($name in $qtRuntime) {
    $source = Join-Path $release $name
    if (Test-Path -LiteralPath $source) {
        Copy-Item -LiteralPath $source -Destination $destination
    }
}
foreach ($directory in @("platforms", "styles", "imageformats", "iconengines", "networkinformation", "tls", "generic")) {
    $source = Join-Path $release $directory
    if (Test-Path -LiteralPath $source) {
        Copy-Item -LiteralPath $source -Destination $destination -Recurse
    }
}

$models = Join-Path $destination "assets\models"
New-Item -ItemType Directory -Path $models -Force | Out-Null
Copy-Item -Path (Join-Path $root "assets\models\*.onnx") -Destination $models
Copy-Item -LiteralPath (Join-Path $root "assets\models\NOTICE.md") -Destination $models

$licenses = Join-Path $destination "licenses"
New-Item -ItemType Directory -Path $licenses -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $root "README.md") -Destination (Join-Path $destination "README.md")
$openCvLicense = Join-Path $root "third_party\opencv\opencv\LICENSE.txt"
if (Test-Path -LiteralPath $openCvLicense) {
    Copy-Item -LiteralPath $openCvLicense -Destination (Join-Path $licenses "OpenCV-LICENSE.txt")
}
Copy-Item -LiteralPath (Join-Path $root "assets\models\NOTICE.md") -Destination (Join-Path $licenses "Models-NOTICE.md")
@"
AETHER 0.3.0 Windows x64 runtime

Qt 6.8.3 is dynamically linked. Distributors must retain the applicable Qt
license notices and source/relink obligations for their edition.
OpenCV 4.10 is distributed under its included license.
The three local ONNX models retain the attribution in Models-NOTICE.md.
Microsoft Visual C++ 2015-2022 x64 runtime is a system prerequisite on a
machine that does not already provide it.
D3D11, DXGI and d3dcompiler are Windows system components and are not bundled.
"@ | Set-Content -LiteralPath (Join-Path $licenses "THIRD_PARTY_NOTICES.txt") -Encoding UTF8

$manifest = Join-Path $destination "runtime_manifest.sha256.txt"
Get-ChildItem -LiteralPath $destination -Recurse -File |
    Where-Object { $_.FullName -ne $manifest } |
    Sort-Object FullName |
    ForEach-Object {
        $relative = $_.FullName.Substring($destination.Length + 1).Replace('\', '/')
        "$((Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash)  $relative"
    } | Set-Content -LiteralPath $manifest -Encoding ASCII

if (-not $NoZip) {
    $zip = "$destination.zip"
    if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip -Force }
    Compress-Archive -Path (Join-Path $destination "*") -DestinationPath $zip -CompressionLevel Optimal
    Write-Host "Portable package: $zip"
}
Write-Host "Staged runtime: $destination"
