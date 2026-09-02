#!/usr/bin/env python3
"""Download the raw battle logs from Hugging Face into data/raw/.

    pip install huggingface_hub
    python scripts/download_data.py                 # everything (~6.8 GB)
    python scripts/download_data.py --only regd regfbo3   # substrings of file names
"""
import argparse
from pathlib import Path

REPO = "cameronangliss/vgc-battle-logs-sv"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="only files whose name contains one of these substrings")
    a = ap.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    files = [f for f in api.list_repo_files(REPO, repo_type="dataset") if f.endswith(".json")]
    if a.only:
        files = [f for f in files if any(s in f for s in a.only)]
    RAW.mkdir(parents=True, exist_ok=True)
    for f in files:
        print("downloading", f)
        hf_hub_download(REPO, f, repo_type="dataset", local_dir=RAW)
    print(f"done: {len(files)} files in {RAW}")


if __name__ == "__main__":
    main()
