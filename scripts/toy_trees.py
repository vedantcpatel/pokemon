"""Three small boosted trees on two matchup summaries (2026 F), to illustrate how the tree member works.

    python scripts/toy_trees.py [outputs/nn/2026regf/best]

Prints each tree and follows one test game through them, in both orders of the teams.
"""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

folder = sys.argv[1] if len(sys.argv) > 1 else "outputs/nn/2026regf/best"
X = ["bring4_calc_damage", "speed_edge"]
d = pd.read_parquet(f"{folder}/best_summaries.parquet", columns=["battle_id"] + X).merge(
    pd.read_parquet(f"{folder}/best_predictions.parquet", columns=["battle_id", "split", "y"]), on="battle_id")
tr, te = d[d.split == "train"], d[d.split == "test"]
bst = lgb.train({"objective": "binary", "num_leaves": 4, "max_depth": 2, "learning_rate": 0.5,
                 "min_data_in_leaf": 200, "verbose": -1, "seed": 0},
                lgb.Dataset(pd.concat([tr[X], -tr[X]]), np.concatenate([tr.y, 1 - tr.y])), 3)


def show(node, ind=""):
    if "leaf_value" in node:
        print(f"{ind}leaf {node['leaf_value']:+.4f}  ({node['leaf_count']:,} games)")
        return
    print(f"{ind}{X[node['split_feature']]} <= {node['threshold']:.3f}?")
    print(f"{ind} yes:"); show(node["left_child"], ind + "    ")
    print(f"{ind} no:"); show(node["right_child"], ind + "    ")


for t in bst.dump_model()["tree_info"]:
    print(f"--- tree {t['tree_index'] + 1}"); show(t["tree_structure"])
ex = d[d.battle_id == "gen9vgc2026regf-2562349462"]
a = bst.predict(ex[X], raw_score=True)[0]; b = bst.predict(-ex[X], raw_score=True)[0]
print(ex[X].round(3).to_string(index=False))
print(f"A first {a:+.4f}, B first {b:+.4f}, P(A wins) {(1 / (1 + np.exp(-a)) + 1 - 1 / (1 + np.exp(-b))) / 2:.3f}")
p = (bst.predict(te[X]) + 1 - bst.predict(-te[X])) / 2
print(f"test log-loss {-np.mean(te.y * np.log(p) + (1 - te.y) * np.log(1 - p)):.4f}")
