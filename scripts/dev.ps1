param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("up-core", "up-full", "down", "reset", "test", "lint", "demo")]
    [string]$Command
)

$ErrorActionPreference = "Stop"
$repositoryRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repositoryRoot

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

function Set-BuildCommit {
    $commit = & git rev-parse HEAD
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to determine the current Git commit for the container build."
    }
    $env:GIT_COMMIT = $commit.Trim()
}

switch ($Command) {
    "up-core" {
        Set-BuildCommit
        Invoke-Checked -Executable "docker" -Arguments @("compose", "--profile", "core", "up", "--build", "-d")
    }
    "up-full" {
        Set-BuildCommit
        Invoke-Checked -Executable "docker" -Arguments @("compose", "--profile", "full", "up", "--build", "-d")
    }
    "down" {
        Invoke-Checked -Executable "docker" -Arguments @("compose", "down")
    }
    "reset" {
        Invoke-Checked -Executable "docker" -Arguments @("compose", "down", "-v")
    }
    "test" {
        Invoke-Checked -Executable "python" -Arguments @("-m", "pytest")
    }
    "lint" {
        Invoke-Checked -Executable "ruff" -Arguments @("check", ".")
    }
    "demo" {
        Invoke-Checked -Executable "python" -Arguments @(
            "simulator\replay.py", "--scenario", "baseline", "--n-rows", "25",
            "--rate", "5", "--seed", "42"
        )
    }
}
