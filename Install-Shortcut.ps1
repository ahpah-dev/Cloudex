# Run once after installing dependencies. No administrator rights needed.
$ErrorActionPreference = 'Stop'
$python = @(
    "$PSScriptRoot\.venv\compat\Scripts\pythonw.exe"
    "$PSScriptRoot\.venv\Scripts\pythonw.exe"
) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $python) { throw 'Install Cloudex into .venv first. See README.md.' }
$shell = New-Object -ComObject WScript.Shell
foreach ($folder in @('Desktop', 'Programs')) {
    $path = Join-Path ([Environment]::GetFolderPath($folder)) 'Cloudex.lnk'
    $shortcut = $shell.CreateShortcut($path)
    $shortcut.TargetPath = $python
    $shortcut.WorkingDirectory = $PSScriptRoot
    $shortcut.Arguments = '"' + $PSScriptRoot + '\Cloudex.pyw"'
    $shortcut.IconLocation = "$PSScriptRoot\assets\cloudex.ico,0"
    $shortcut.Description = 'Cloudex — local AI workspace'
    $shortcut.Save()
    Write-Output $path
}
