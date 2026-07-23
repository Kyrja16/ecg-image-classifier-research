[CmdletBinding()]
param(
    [string]$ModelPath,
    [switch]$SkipTests
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $scriptDir "..")).Path
$modelName = "best_model_wo_aggr_errors.pth"
$expectedHash = "0E3D2314744CA61E44CA45E399F0134639FE343826BC896B69BBF8ED7AC56FE5"

if ([string]::IsNullOrWhiteSpace($ModelPath)) {
    $localCandidate = Join-Path (Join-Path $repoRoot "models") $modelName
    $parentCandidate = Join-Path (Split-Path -Parent $repoRoot) $modelName
    if (Test-Path -LiteralPath $localCandidate -PathType Leaf) {
        $ModelPath = $localCandidate
    }
    elseif (Test-Path -LiteralPath $parentCandidate -PathType Leaf) {
        $ModelPath = $parentCandidate
    }
    else {
        throw "Model not found. Pass -ModelPath C:\path\$modelName"
    }
}

$resolvedModel = (Resolve-Path -LiteralPath $ModelPath).Path
$actualHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $resolvedModel).Hash.ToUpperInvariant()
if ($actualHash -ne $expectedHash) {
    throw "Model SHA-256 mismatch. Expected $expectedHash, got $actualHash"
}

Push-Location $repoRoot
try {
    if (-not $SkipTests) {
        python -m pytest
        if ($LASTEXITCODE -ne 0) {
            throw "Tests failed with exit code $LASTEXITCODE"
        }
    }

    python -m PyInstaller --noconfirm --clean ECGImageClassifier.spec
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE"
    }

    $bundleDir = Join-Path $repoRoot "dist\ECGImageClassifier"
    $exePath = Join-Path $bundleDir "ECGImageClassifier.exe"
    if (-not (Test-Path -LiteralPath $exePath -PathType Leaf)) {
        throw "Expected executable was not created: $exePath"
    }

    $modelsDir = Join-Path $bundleDir "models"
    New-Item -ItemType Directory -Path $modelsDir -Force | Out-Null
    $bundledModel = Join-Path $modelsDir $modelName
    Copy-Item -LiteralPath $resolvedModel -Destination $bundledModel -Force

    $copiedHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $bundledModel).Hash.ToUpperInvariant()
    if ($copiedHash -ne $expectedHash) {
        throw "Copied model failed SHA-256 verification"
    }

    @(
        "$modelName"
        "SHA-256: $copiedHash"
        "Research use only; not clinically validated."
    ) | Set-Content -LiteralPath (Join-Path $bundleDir "MODEL_SHA256.txt") -Encoding UTF8

    Write-Host ""
    Write-Host "Build completed:"
    Write-Host "  $exePath"
    Write-Host "  $bundledModel"
}
finally {
    Pop-Location
}
