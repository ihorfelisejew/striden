param([int]$Port = 8001)
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'storefront\run.ps1') -Port $Port
