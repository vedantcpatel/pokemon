# Move the Hugging Face log files from the Downloads folder into data/raw and stage them.
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File scripts\import_downloads.ps1
$repo = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$src  = Join-Path $env:USERPROFILE "Downloads"
$dst  = Join-Path $repo "data\raw"
New-Item -ItemType Directory -Force -Path $dst | Out-Null
$files = Get-ChildItem -Path $src -Filter "logs_gen9vgc*.json"
if ($files.Count -eq 0) { Write-Host "no logs_gen9vgc*.json files in $src"; exit 1 }
foreach ($f in $files) {
    $target = Join-Path $dst $f.Name
    if (Test-Path $target) {
        $existing = Get-Item $target
        if ($existing.Length -eq $f.Length) { Write-Host "skip (same size already present): $($f.Name)"; continue }
    }
    Write-Host "moving $($f.Name) ($([math]::Round($f.Length/1MB)) MB)"
    Move-Item -Force $f.FullName $target
}
Set-Location $repo
git lfs install --local | Out-Null
git add data/raw/*.json
git status --short data/raw
Write-Host ""
Write-Host "Staged. Commit with:  git commit -m 'added raw battle logs'"
Write-Host "Then extract with:    python -m vgcparse extract data/raw/*.json --out data/processed --workers 4"
