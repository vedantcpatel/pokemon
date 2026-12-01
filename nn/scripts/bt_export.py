"""Export the games and split used by the neural models in the layout of bt/model/model.qmd
(battle_id, split, y, A1..A6, B1..B6 with species names), so the Bradley-Terry model can be fitted
and scored on the same training and test games.

    python nn/scripts/bt_export.py 2026regf nn/outputs/2026regf/bt_games.csv
"""
import sys
import numpy as np
import pandas as pd
from vgcparse import load_table
from vgcnn.data import build_dataset, _formats_for

reg, out = sys.argv[1], sys.argv[2]
ds = build_dataset(reg)
mons = load_table("pokemon", formats=_formats_for(reg, None), columns=["battle_id", "side", "member_slot", "species"])
mons = mons[mons["battle_id"].isin(ds.battle_id)].sort_values(["battle_id", "side", "member_slot"])
mons["slot"] = np.where(mons["side"] == "p1", "A", "B") + (mons.groupby(["battle_id", "side"]).cumcount() + 1).astype(str)
wide = mons.pivot(index="battle_id", columns="slot", values="species")
games = pd.DataFrame({"battle_id": ds.battle_id, "split": ds.split, "y": ds.y.astype(int), "group": ds.group,
                      "game_number": ds.game_number}).merge(wide, left_on="battle_id", right_index=True)
cols = [f"{s}{i}" for s in "AB" for i in range(1, 7)]
games = games.dropna(subset=cols)
games = games[games[[f"A{i}" for i in range(1, 7)]].nunique(axis=1).eq(6) & games[[f"B{i}" for i in range(1, 7)]].nunique(axis=1).eq(6)]
games.to_csv(out, index=False)
print(len(games), games["split"].value_counts().to_dict())
