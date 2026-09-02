# nn — neural-network battle-outcome models (Jacob)

Python side of the project. Reads the parsed tables (`data/processed/`) through `vgcparse.load_table`
and the shared cleaning / splits in `vgcdata.clean`, so the sample is identical to the BT side.

Planned contents: `datasets.py` (row-per-game "team preview" dataset with vocab ids, Elo, player
history, series context), `baseline_lgbm.py`, `deepsets.py`, `transformer.py`, `evaluate.py`.
