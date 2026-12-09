$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$dest = Join-Path $root 'web-deployment/assets'
New-Item -ItemType Directory -Force -Path $dest | Out-Null
Copy-Item -LiteralPath (Join-Path $root 'Blink Count/models/face_landmarker.task') -Destination (Join-Path $dest 'face_landmarker.task') -Force
Copy-Item -LiteralPath (Join-Path $root 'Virtual Glasses/glasses_PNG54351.png') -Destination (Join-Path $dest 'glasses.png') -Force
foreach ($name in @('angry','happy','neutral','sad')) {
    Copy-Item -LiteralPath (Join-Path $root "expresion emoticon/assets/emoticons/$name.png") -Destination (Join-Path $dest "$name.png") -Force
}
Get-ChildItem -LiteralPath $dest | Select-Object Name, Length
Write-Host 'Assets copied. Original files remain unchanged.'
