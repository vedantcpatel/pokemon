# data/raw — Showdown battle logs (Hugging Face `cameronangliss/vgc-battle-logs-sv`)

Put the 18 JSON files of the dataset here, named exactly as on Hugging Face:

```
logs_gen9vgc2023regd.json        logs_gen9vgc2025regg.json        logs_gen9vgc2026regf.json
logs_gen9vgc2024regf.json        logs_gen9vgc2025reggbo3.json     logs_gen9vgc2026regfbo3.json
logs_gen9vgc2024regfbo3.json     logs_gen9vgc2025regh.json        logs_gen9vgc2026regi.json
logs_gen9vgc2024regg.json        logs_gen9vgc2025reghbo3.json     logs_gen9vgc2026regibo3.json
logs_gen9vgc2024reggbo3.json     logs_gen9vgc2025regi.json
logs_gen9vgc2024regh.json        logs_gen9vgc2025regibo3.json
logs_gen9vgc2024reghbo3.json     logs_gen9vgc2025regjbo3.json
```

Total: 936,352 battles, ~6.8 GB. Every file is one JSON object
`{"<battle-id>": [<upload_time_epoch_s>, "<battle log text>"], ...}`.

Ways to fill this folder:

* `python scripts/download_data.py` — downloads from Hugging Face (needs `pip install huggingface_hub`).
* `powershell scripts/import_downloads.ps1` — moves already-downloaded copies out of `%USERPROFILE%\Downloads` and stages them with git LFS.

`*.json` in this folder is tracked with **git LFS** (see `.gitattributes`). Note GitHub's
free LFS quota is 1 GB of storage/bandwidth per month; pushing the whole dataset needs
LFS data packs on the remote, otherwise keep the big files local and use the download script.

Provenance: scraped from https://replay.pokemonshowdown.com by
https://github.com/cameronangliss/vgc-bench/blob/main/vgc_bench/scrape_logs.py, keeping only
replays with 6 Pokémon per side, `|turn|1` reached, an Open Team Sheet (`|showteam|`) for both
sides, unambiguous team members, and no Zoroark/Zorua. Paper: Angliss et al., *VGC-Bench*,
AAMAS 2026 (arXiv:2506.10326). License: MIT.
