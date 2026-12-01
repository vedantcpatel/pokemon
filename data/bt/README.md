# data/bt — Bradley–Terry inputs (git-ignored, rebuild with `python -m vgcdata bt`)

```
python -m vgcdata bt --unit species      --team sheet   --out data/bt/species_sheet
python -m vgcdata bt --unit species_role --team sheet   --out data/bt/species_role_sheet
python -m vgcdata bt --unit species      --team brought --out data/bt/species_brought
```

Each variant has one folder per regulation (`2024regg`, `2025regi`, …; Bo1 + Bo3 pooled) with
`matches.parquet`, `design_long.parquet`, `design.npz` + `columns.json`, `units.parquet`,
`pairs.parquet`, `_manifest.json`. Format details and an R loader are in `shared/docs/bradley-terry-notes.md`.
