# Parse every raw log file into parquet tables under data/processed (Windows helper).
$repo = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $repo
python -m vgcparse extract "data/raw/*.json" --out data/processed --workers 4 @args
