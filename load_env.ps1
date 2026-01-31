# Dot-source this script to load variables from .env into the current session
# Usage: .\load_env.ps1

$envFile = Join-Path (Get-Location) '.env'
if (-Not (Test-Path $envFile)) {
    Write-Error ".env file not found at $envFile"
    return
}

Get-Content $envFile | ForEach-Object {
    $line = $_.Trim()
    if ($line -eq '' -or $line.StartsWith('#')) { return }
    $parts = $line -split '=', 2
    if ($parts.Length -ne 2) { return }
    $name = $parts[0].Trim()
    $value = $parts[1].Trim().Trim('"')
    $env:$name = $value
}
Write-Host "Loaded environment variables from .env"
