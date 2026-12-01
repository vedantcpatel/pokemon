"""Three small boosted trees on two matchup summaries (2026 F), to illustrate how the tree member works.

    python nn/scripts/toy_trees.py [nn/outputs/2026regf]

Prints each tree, follows one test game through them in both orders of the teams, and writes
<out>/toy_trees.csv (one row per node) and <out>/toy_trees_example.csv (the game's path) for the notebook.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "nn/outputs/2026regf")
folder = out / "best"
X = ["bring4_calc_damage", "speed_edge"]
d = pd.read_parquet(folder / "best_summaries.parquet", columns=["battle_id"] + X).merge(
    pd.read_parquet(folder / "best_predictions.parquet", columns=["battle_id", "split", "y"]), on="battle_id")
tr, te = d[d.split == "train"], d[d.split == "test"]
bst = lgb.train({"objective": "binary", "num_leaves": 4, "max_depth": 2, "learning_rate": 0.5,
                 "min_data_in_leaf": 200, "verbose": -1, "seed": 0},
                lgb.Dataset(pd.concat([tr[X], -tr[X]]), np.concatenate([tr.y, 1 - tr.y])), 3)

rows = []


def walk(node, tree, node_id, parent, side, depth):
    r = {"tree": tree, "node": node_id, "parent": parent, "side": side, "depth": depth}
    if "leaf_value" in node:
        r.update(feature="", threshold=np.nan, value=node["leaf_value"], games=node["leaf_count"], leaf_index=node["leaf_index"])
        rows.append(r); return
    r.update(feature=X[node["split_feature"]], threshold=node["threshold"], value=np.nan, games=node["internal_count"])
    rows.append(r)
    walk(node["left_child"], tree, 2 * node_id + 1, node_id, "yes", depth + 1)
    walk(node["right_child"], tree, 2 * node_id + 2, node_id, "no", depth + 1)


def show(node, ind=""):
    if "leaf_value" in node:
        print(f"{ind}leaf {node['leaf_value']:+.4f}  ({node['leaf_count']:,} games)")
        return
    print(f"{ind}{X[node['split_feature']]} <= {node['threshold']:.3f}?")
    print(f"{ind} yes:"); show(node["left_child"], ind + "    ")
    print(f"{ind} no:"); show(node["right_child"], ind + "    ")


for t in bst.dump_model()["tree_info"]:
    print(f"--- tree {t['tree_index'] + 1}"); show(t["tree_structure"])
    walk(t["tree_structure"], t["tree_index"] + 1, 0, -1, "", 0)
nodes = pd.DataFrame(rows)
nodes.to_csv(out / "toy_trees.csv", index=False)

ex = d[d.battle_id == "gen9vgc2026regf-2562349462"]
a = bst.predict(ex[X], raw_score=True)[0]; b = bst.predict(-ex[X], raw_score=True)[0]
leaf_a = bst.predict(ex[X], pred_leaf=True)[0]; leaf_b = bst.predict(-ex[X], pred_leaf=True)[0]
leaf_nodes = {t: nodes[(nodes.tree == t) & nodes.feature.eq("")].set_index("leaf_index")["node"].to_dict() for t in nodes.tree.unique()}
# values per tree in each order
contrib_a = [bst.predict(ex[X], raw_score=True, num_iteration=k)[0] for k in (1, 2, 3)]
contrib_b = [bst.predict(-ex[X], raw_score=True, num_iteration=k)[0] for k in (1, 2, 3)]
per_tree_a = np.diff([0] + contrib_a); per_tree_b = np.diff([0] + contrib_b)
pd.DataFrame({"tree": [1, 2, 3] * 2, "order": ["A first"] * 3 + ["B first"] * 3,
              "leaf_node": [leaf_nodes[t + 1][leaf_a[t]] for t in range(3)] + [leaf_nodes[t + 1][leaf_b[t]] for t in range(3)],
              "value": list(per_tree_a) + list(per_tree_b)}).to_csv(out / "toy_trees_example.csv", index=False)
print(ex[X].round(3).to_string(index=False))
print(f"A first {a:+.4f}, B first {b:+.4f}, P(A wins) {(1 / (1 + np.exp(-a)) + 1 - 1 / (1 + np.exp(-b))) / 2:.3f}")
p = (bst.predict(te[X]) + 1 - bst.predict(-te[X])) / 2
print(f"test log-loss {-np.mean(te.y * np.log(p) + (1 - te.y) * np.log(1 - p)):.4f}")
