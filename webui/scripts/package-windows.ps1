[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $EngineBuild,
    [string] $EngineSource = (Join-Path $PSScriptRoot '../..'),
    [string] $Launcher = (Join-Path $PSScriptRoot '../build/fusionrt-launcher.exe'),
    [string] $OutputDirectory = (Join-Path $PSScriptRoot '../build/releases'),
    [string] $CudaRoot = $env:CUDA_PATH,
    [string] $MsvcRedist = $env:VCToolsRedistDir,
    [switch] $UseInstalledCuda
)

$ErrorActionPreference = 'Stop'
$engineDirectory = (Resolve-Path -LiteralPath $EngineBuild).ProviderPath
$engineSourceDirectory = (Resolve-Path -LiteralPath $EngineSource).ProviderPath
$engine = (Resolve-Path -LiteralPath (Join-Path $engineDirectory 'fusionrt.exe')).ProviderPath
$launcherFile = (Resolve-Path -LiteralPath $Launcher).ProviderPath
$cache = Get-Content -LiteralPath (Join-Path $engineDirectory 'CMakeCache.txt')
if ($cache -notcontains 'FUSIONRT_ENABLE_CUDA:BOOL=ON') {
    throw 'Build a CUDA-enabled FusionRT engine before packaging.'
}
$archLine = $cache | Where-Object { $_ -match '^CMAKE_CUDA_ARCHITECTURES:[^=]+=' } | Select-Object -First 1
if (-not $archLine) {
    throw 'The engine build must list its CUDA architectures.'
}
$architectures = ($archLine -split '=', 2)[1] -split ';'
$versionOutput = & $engine --version
$versionMatch = [regex]::Match("$versionOutput", '^fusionrt ([\w.-]+)$')
if ($LASTEXITCODE -ne 0 -or -not $versionMatch.Success) {
    throw 'Could not read the engine version. Check the CUDA and MSVC build environment.'
}
$engineVersion = $versionMatch.Groups[1].Value

if (-not $CudaRoot -or -not $MsvcRedist) {
    throw 'Pass -CudaRoot and -MsvcRedist or run in an x64 Visual Studio Developer PowerShell with CUDA.'
}
$cuda = (Resolve-Path -LiteralPath $CudaRoot).ProviderPath
$crt = Get-ChildItem -LiteralPath (Join-Path $MsvcRedist 'x64') -Directory -Filter 'Microsoft.VC*.CRT' |
    Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'msvcp140.dll') } | Select-Object -First 1
if (-not $crt) {
    throw 'The Visual C++ x64 redistributable CRT was not found.'
}

# Resolve imports from the binaries so the ZIP contains the exact runtime subset.
$dumpbin = (Get-Command dumpbin.exe).Source
$pending = [System.Collections.Generic.Queue[string]]::new()
$seen = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
$driverDLLs = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
[void] $driverDLLs.Add('nvcuda.dll')
$cudaDLLs = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
$systemDLLs = @('advapi32.dll', 'dxgi.dll', 'kernel32.dll', 'ntdll.dll', 'shell32.dll', 'ucrtbase.dll', 'user32.dll', 'ws2_32.dll')
$runtime = @{}
$pending.Enqueue($engine)
$pending.Enqueue($launcherFile)
while ($pending.Count) {
    $imports = & $dumpbin /nologo /dependents ($pending.Dequeue())
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not read DLL imports.'
    }
    foreach ($line in $imports) {
        if ($line -notmatch '^\s+([\w.-]+\.dll)\s*$') {
            continue
        }
        $dll = $Matches[1].ToLowerInvariant()
        if (-not $seen.Add($dll)) {
            continue
        }
        if ($dll -in @('nvcuda.dll', 'nvml.dll', 'vulkan-1.dll')) {
            [void] $driverDLLs.Add($dll)
            continue
        }
        $source = $null
        if ($dll -match '^(?:cublas(?:lt)?|cudart)64_\d+\.dll$') {
            [void] $cudaDLLs.Add($dll)
            $source = @('bin/x64', 'bin') | ForEach-Object { Join-Path (Join-Path $cuda $_) $dll } |
                Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
        } elseif ($dll -match '^(?:msvcp|vcruntime|concrt)140[\w]*\.dll$') {
            $source = Join-Path $crt.FullName $dll
        } elseif ($dll -match '^(?:api|ext)-ms-win-' -or $dll -in $systemDLLs) {
            continue
        }
        if (-not $source -or -not (Test-Path -LiteralPath $source -PathType Leaf)) {
            throw "The build imports $dll but its redistributable file could not be located."
        }
        $runtime[$dll] = $source
        $pending.Enqueue($source)
    }
}

[void] (New-Item -ItemType Directory -Force -Path $OutputDirectory)
$out = (Resolve-Path -LiteralPath $OutputDirectory).ProviderPath
$bundleName = "FusionRT-$engineVersion-windows-x64-cuda"
if ($UseInstalledCuda) { $bundleName += '-use-installed-runtime' }
$archive = Join-Path $out "$bundleName.zip"
if (Test-Path -LiteralPath $archive) {
    throw "An archive already exists at $archive. Select a new output directory."
}
$stage = Join-Path $out ('.stage-' + [guid]::NewGuid().ToString('N'))
$temporaryZip = "$stage.zip"
try {
    [void] (New-Item -ItemType Directory -Path $stage)
    $bundle = Join-Path $stage $bundleName
    [void] (New-Item -ItemType Directory -Path $bundle)
    Copy-Item -LiteralPath $engine -Destination (Join-Path $bundle 'fusionrt.exe')
    Copy-Item -LiteralPath $launcherFile -Destination (Join-Path $bundle 'fusionrt-launcher.exe')
    $dashboardDirectory = Join-Path $PSScriptRoot '../build/dashboard'
    $dashboard = New-Item -ItemType Directory -Path (Join-Path $bundle 'dashboard')
    foreach ($asset in 'dashboard.html', 'dashboard.js', 'dashboard.css', 'THIRD_PARTY_LICENSES.txt') {
        Copy-Item -LiteralPath (Join-Path $dashboardDirectory $asset) -Destination $dashboard.FullName
    }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'windows-quickstart.md') -Destination (Join-Path $bundle 'START-HERE.md')
    if ($UseInstalledCuda) {
        Add-Content -LiteralPath (Join-Path $bundle 'START-HERE.md') -Encoding UTF8 -Value @(
            '', 'This ZIP uses an existing CUDA runtime. The DLLs listed under cuda_runtime_libraries in manifest.json must be next to fusionrt.exe or available on PATH.',
            '', '此版本复用已有的 CUDA 运行库。manifest.json 的 cuda_runtime_libraries 列出的 DLL 须与 fusionrt.exe 同目录，或位于 PATH 中。'
        )
    }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../public/licenses') -Destination $bundle -Recurse
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../dist/THIRD_PARTY_LICENSES.txt') -Destination (Join-Path $bundle 'licenses/webui.txt')
    Copy-Item -LiteralPath (Join-Path $engineSourceDirectory 'LICENSE') -Destination (Join-Path $bundle 'licenses/fusionrt.txt')
    Copy-Item -LiteralPath (Join-Path $engineSourceDirectory 'THIRD_PARTY_NOTICES.md') -Destination (Join-Path $bundle 'licenses/THIRD_PARTY_NOTICES.md')
    Copy-Item -LiteralPath (Join-Path $cuda 'EULA.txt') -Destination (Join-Path $bundle 'licenses/nvidia-cuda.txt')
    if ($cache -contains 'FUSIONRT_ENABLE_VULKAN:BOOL=ON') {
        Copy-Item -LiteralPath (Join-Path $engineDirectory 'shaders') -Destination $bundle -Recurse
    }
    foreach ($dll in $runtime.Keys) {
        if ($UseInstalledCuda -and $cudaDLLs.Contains($dll)) { continue }
        Copy-Item -LiteralPath $runtime[$dll] -Destination (Join-Path $bundle $dll)
    }
    $manifest = [ordered] @{
        engine_version = $engineVersion
        cuda_architectures = @($architectures)
        driver_libraries = @($driverDLLs | Sort-Object)
        files = [ordered] @{}
    }
    if ($UseInstalledCuda) {
        $manifest.cuda_runtime_included = $false
        $manifest.cuda_runtime_libraries = @($cudaDLLs | Sort-Object)
    }
    Get-ChildItem -LiteralPath $bundle -Recurse -File | Sort-Object FullName | ForEach-Object {
        $name = $_.FullName.Substring($bundle.Length + 1).Replace('\', '/')
        $manifest.files[$name] = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    $manifest | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $bundle 'manifest.json') -Encoding UTF8
    & tar.exe --format zip --options zip:compression-level=9 -cf $temporaryZip -C $stage $bundleName
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not create the portable ZIP.'
    }
    Move-Item -LiteralPath $temporaryZip -Destination $archive
    $hash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $bundleName.zip" | Set-Content -LiteralPath "$archive.sha256" -Encoding Ascii
    Get-Item -LiteralPath $archive
} finally {
    if (Test-Path -LiteralPath $temporaryZip -PathType Leaf) {
        Remove-Item -LiteralPath $temporaryZip
    }
    if (Test-Path -LiteralPath $stage -PathType Container) {
        $resolvedStage = (Resolve-Path -LiteralPath $stage).ProviderPath
        if ((Split-Path -Parent $resolvedStage) -eq $out -and (Split-Path -Leaf $resolvedStage) -match '^\.stage-[a-f0-9]{32}$') {
            Remove-Item -LiteralPath $resolvedStage -Recurse -Force
        }
    }
}
