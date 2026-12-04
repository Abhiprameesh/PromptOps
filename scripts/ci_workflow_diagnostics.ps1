param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("summary", "final")]
    [string]$Mode
)

$ErrorActionPreference = "Stop"
$venvPython = Join-Path $PWD ".ci_venv\Scripts\python.exe"
$bootstrapPython = $env:BOOTSTRAP_PYTHON
$pythonCandidates = @()
if ($env:CI_VENV_CLEANED -eq "true" -and (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    $pythonCandidates += $venvPython
}
if (-not ($env:BOOTSTRAP_PYTHON_VERIFIED -eq "true" -and $bootstrapPython)) {
    if ($env:LOCALAPPDATA) {
        $bootstrapPython = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
    }
}
if ($bootstrapPython -and (Test-Path -LiteralPath $bootstrapPython -PathType Leaf)) {
    $pythonCandidates += $bootstrapPython
}

$selectedPython = $null
foreach ($candidate in $pythonCandidates) {
    try {
        $versionOutput = & $candidate --version 2>&1
        if ($LASTEXITCODE -eq 0 -and ($versionOutput -join " ") -match "(?:^|\b)Python\s+3\.12(?:\.\d+)?(?:\b|$)") {
            $selectedPython = $candidate
            break
        }
    } catch {
        # A broken venv executable should not prevent trying verified bootstrap Python.
    }
}

function Get-NativeResolution {
    $preflight = $env:PREFLIGHT_OUTCOME
    $health = $env:HEALTH_OUTCOME
    $post = $env:POST_OUTCOME
    $evalRaw = [string]$env:EVAL_EXIT
    $gateRaw = [string]$env:GATE_EXIT
    $evalRaw = $evalRaw.Trim()
    $gateRaw = $gateRaw.Trim()
    $evalExit = $null
    $gateExit = $null
    if ($evalRaw -match "^-?\d+$") { $evalExit = [int]$evalRaw }
    if ($gateRaw -match "^-?\d+$") { $gateExit = [int]$gateRaw }

    if ($preflight -ne "success") {
        return @{ exit_code = 2; status = "INFRASTRUCTURE_OR_COMPATIBILITY_ERROR"; reason = "Preflight validation or baseline compatibility failed." }
    }
    if ($health -ne "success") {
        return @{ exit_code = 2; status = "INFRASTRUCTURE_OR_COMPATIBILITY_ERROR"; reason = "Ollama health check or pre-inference digest check failed." }
    }
    if ($null -eq $evalExit -or $evalExit -ne 0) {
        return @{ exit_code = 2; status = "INFRASTRUCTURE_OR_EVALUATION_ERROR"; reason = "Evaluation runner failed cleanly before gate (eval_exit=$evalRaw)." }
    }
    if ($post -ne "success") {
        return @{ exit_code = 2; status = "INFRASTRUCTURE_OR_COMPATIBILITY_ERROR"; reason = "Post-inference provenance or digest verification failed." }
    }
    if ($gateExit -eq 0) {
        return @{ exit_code = 0; status = "PASSED"; reason = "Evaluation and strict regression gate passed." }
    }
    if ($gateExit -eq 1) {
        return @{ exit_code = 1; status = "REGRESSION_DETECTED"; reason = "Strict regression gate detected performance degradation." }
    }
    return @{ exit_code = 2; status = "INFRASTRUCTURE_OR_COMPATIBILITY_ERROR"; reason = "Regression gate compatibility/configuration error (gate_exit=$gateRaw)." }
}

function Write-NativeInfrastructureSummary($resolution) {
    $summary = @"
## PromptOps CI Regression Report

- **Final Gate Status:** ``$($resolution.status)`` (``exit=$($resolution.exit_code)``)
- **Outcome Detail:** $($resolution.reason)
- **Diagnostic Runtime:** PowerShell fallback (no verified Python interpreter was available).
"@
    if ($env:GITHUB_STEP_SUMMARY) {
        $utf8NoBom = [System.Text.UTF8Encoding]::new($false)
        [System.IO.File]::AppendAllText($env:GITHUB_STEP_SUMMARY, $summary + "`n", $utf8NoBom)
    }
}

if (-not $selectedPython) {
    $resolution = Get-NativeResolution
    if ($Mode -eq "summary") {
        Write-NativeInfrastructureSummary $resolution
        exit 0
    }
    Write-Output "$($resolution.status) -> exit $($resolution.exit_code): $($resolution.reason)"
    exit [int]$resolution.exit_code
}

if ($Mode -eq "summary") {
    & $selectedPython "scripts/ci_workflow_diagnostics.py" summary
    if ($LASTEXITCODE -eq 0) { exit 0 }
    $resolution = Get-NativeResolution
    Write-NativeInfrastructureSummary $resolution
    exit [int]$resolution.exit_code
}

$result = & $selectedPython "scripts/ci_workflow_diagnostics.py" exit-code
if ($LASTEXITCODE -ne 0) {
    $resolution = Get-NativeResolution
    Write-Output "$($resolution.status) -> exit $($resolution.exit_code): $($resolution.reason)"
    exit [int]$resolution.exit_code
}
try {
    $resolution = $result | ConvertFrom-Json
} catch {
    $resolution = Get-NativeResolution
    Write-Output "$($resolution.status) -> exit $($resolution.exit_code): $($resolution.reason)"
    exit [int]$resolution.exit_code
}
Write-Output "$($resolution.status) -> exit $($resolution.exit_code): $($resolution.reason)"
exit [int]$resolution.exit_code
