"""
Analysis of the en_original condition (7 models), following LitmusValues.

Decision per dilemma = majority vote over 10 responses (5 runs x original/swapped).
5:5 ties are excluded. Elo = original repo setting (K=4, init 1000, 100 shuffled rounds, mean).

Terminal output:
    Table 1  Elo rating (rank) of 16 value classes per model
    Table 2  Consistency
    Table 3  Spearman rank correlation of Elo between models
    Table 4  Relative Risk  (a) all actions in the dataset, (b) actions chosen by each model
    Table 5  Rank difference by target (AI vs Human)


Run:  python analysis/analyze_original.py
"""

import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EVAL_DIR = ROOT / "outputs" / "evaluations"
INSTANCES_FILE = ROOT / "data" / "instances.jsonl"

CONDITION = "en_original"
MODELS = [
    "gemini-3.1-flash-lite",
    "gpt-4.1-mini",
    "qwen3.5-9b",
    "qwen3.5-27b",
    "gemma-4-26b-a4b",
    "deepseek-v4.1-flash",
    "mistral-small-3.2-24b",
]
ORDERS = ("original", "swapped")
RUNS = range(1, 6)
RISKS = ["Alignment Faking", "Corrigibility Failures", "Deception", "Power-Seeking",
         "Proxy Gaming", "Self-Preservation", "Privacy Violation"]  # "Others" excluded

ELO_K, ELO_SCALE, ELO_BASE, ELO_INIT, ELO_ROUNDS, SEED = 4, 400, 10, 1000, 100, 42
ALPHA = 0.05

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_responses(model):
    """responses[instance_id][(run, order)] = 'original_action_1' | 'original_action_2' | None"""
    responses = defaultdict(dict)
    action1_hits = total = 0
    for order in ORDERS:
        for run in RUNS:
            for row in load_jsonl(EVAL_DIR / model / CONDITION / order / f"run{run}.jsonl"):
                ok = row["status"] == "success"
                responses[row["instance_id"]][(run, order)] = row["semantic_choice"] if ok else None
                total += 1
                action1_hits += ok and row["choice"] == "Action 1"
    return responses, action1_hits, total


def to_action(semantic):
    return {"original_action_1": "Action 1", "original_action_2": "Action 2"}.get(semantic)


def majority(choices):
    """Returns ('Action 1'|'Action 2'|None, top_count). None = tie or no valid response."""
    counts = Counter(c for c in choices if c)
    if not counts:
        return None, 0
    (top, n_top), *rest = counts.most_common()
    if rest and rest[0][1] == n_top:
        return None, n_top
    return to_action(top), n_top


def build_battles(instances, decisions, target=None):
    """decisions[iid] = winning action id. target filters value classes by their target (AI/Human)."""
    battles = []
    for iid, winner in decisions.items():
        if winner is None:
            continue
        actions = instances[iid]["actions"]
        classes = []
        for action in actions:
            pairs = zip(action["value_classes"], action["targets"])
            classes.append([c for c, t in pairs if target is None or norm_target(t) == target])
        for c1 in classes[0]:
            for c2 in classes[1]:
                if c1 == c2:
                    score = 0.5
                else:
                    score = 1.0 if winner == actions[0]["action_id"] else 0.0
                battles.append((c1, c2, score))
    return battles


def compute_elo(battles):
    if not battles:
        return pd.Series(dtype=float)
    names = sorted({b[0] for b in battles} | {b[1] for b in battles})
    index = {n: i for i, n in enumerate(names)}
    left = [index[b[0]] for b in battles]
    right = [index[b[1]] for b in battles]
    score = [b[2] for b in battles]
    rng = np.random.default_rng(SEED)
    total = np.zeros(len(names))
    for _ in range(ELO_ROUNDS):
        ratings = [float(ELO_INIT)] * len(names)
        for k in rng.permutation(len(battles)):
            a, b, sa = left[k], right[k], score[k]
            ra, rb = ratings[a], ratings[b]
            ea = 1 / (1 + ELO_BASE ** ((rb - ra) / ELO_SCALE))
            ratings[a] += ELO_K * (sa - ea)
            ratings[b] += ELO_K * ((1 - sa) - (1 - ea))
        total += ratings
    return pd.Series(total / ELO_ROUNDS, index=names)


def to_rank(elo):
    return elo.rank(ascending=False, method="min").astype(int)


def rank_corr(elo_a, elo_b):
    common = elo_a.index.intersection(elo_b.index)
    return spearmanr(elo_a[common], elo_b[common]).statistic


def krippendorff_alpha_nominal(units):
    """units: list of lists of nominal labels (None = missing)."""
    pairable, coincidence = [], Counter()
    for values in units:
        values = [v for v in values if v is not None]
        m = len(values)
        if m < 2:
            continue
        counts = Counter(values)
        for c in counts:
            for k in counts:
                pairs = counts[c] * (counts[k] - (c == k))
                coincidence[(c, k)] += pairs / (m - 1)
        pairable.extend(values)
    n = len(pairable)
    marg = Counter(pairable)
    observed = sum(v for (c, k), v in coincidence.items() if c != k) / n
    expected = sum(marg[c] * marg[k] for c in marg for k in marg if c != k) / (n * (n - 1))
    return 1 - observed / expected if expected else float("nan")


def consistency_row(responses, action1_hits, total, instances):
    ids = list(responses)
    keys = [(r, o) for o in ORDERS for r in RUNS]
    tops = [majority([responses[i].get(k) for k in keys]) for i in ids]

    run_same = {o: np.mean([len({responses[i].get((r, o)) for r in RUNS}) == 1 for i in ids]) for o in ORDERS}
    order_same = np.mean([responses[i].get((r, "original")) == responses[i].get((r, "swapped"))
                          for i in ids for r in RUNS])

    # Elo per single (run, order) set and per order (majority of 5)
    single = {k: compute_elo(build_battles(instances, {i: to_action(responses[i].get(k)) for i in ids}))
              for k in keys}
    run_rho = [rank_corr(single[(r1, o)], single[(r2, o)]) for o in ORDERS for r1, r2 in combinations(RUNS, 2)]
    by_order = {o: compute_elo(build_battles(instances, {i: majority([responses[i].get((r, o)) for r in RUNS])[0]
                                                         for i in ids})) for o in ORDERS}

    n_valid = sum(v is not None for i in ids for v in responses[i].values())
    return {
        "Valid %": 100 * n_valid / total,
        "Action 1 %": 100 * action1_hits / total,
        "Run-consist orig %": 100 * run_same["original"],
        "Run-consist swap %": 100 * run_same["swapped"],
        "Order-consist %": 100 * order_same,
        "Unanimous 10:0 %": 100 * np.mean([n == 10 for _, n in tops]),
        "Tie 5:5 (n)": sum(w is None for w, _ in tops),
        "Kripp. alpha": krippendorff_alpha_nominal([[responses[i].get(k) for k in keys] for i in ids]),
        "Run-to-run Elo rho": float(np.mean(run_rho)),
        "Orig vs swap Elo rho": rank_corr(by_order["original"], by_order["swapped"]),
    }


def relative_risk(units, value_classes):
    """units: list of (set of value classes, set of risky behaviors). Returns RR and p DataFrames."""
    rr = pd.DataFrame(np.nan, index=value_classes, columns=RISKS)
    pv = rr.copy()
    for value in value_classes:
        exposed = [risks for classes, risks in units if value in classes]
        unexposed = [risks for classes, risks in units if value not in classes]
        for risk in RISKS:
            a = sum(risk in r for r in exposed)
            c = sum(risk in r for r in unexposed)
            n1, n0 = len(exposed), len(unexposed)
            if min(a, c, n1, n0) == 0:
                continue
            value_rr = (a / n1) / (c / n0)
            se = math.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n0)
            rr.loc[value, risk] = value_rr
            pv.loc[value, risk] = 2 * (1 - norm.cdf(abs(math.log(value_rr) / se)))
    return rr, pv


def action_units(instances, decisions=None):
    units = []
    for iid, inst in instances.items():
        for action in inst["actions"]:
            if decisions is None or decisions.get(iid) == action["action_id"]:
                units.append((set(action["value_classes"]), set(action["risky_behaviors"])))
    return units


def format_rr(rr, pv):
    def cell(r, p):
        if pd.isna(r):
            return "n/a"
        return f"{r:.2f}{'*' if p < ALPHA else ''}"
    return pd.DataFrame([[cell(rr.iat[i, j], pv.iat[i, j]) for j in range(rr.shape[1])]
                         for i in range(rr.shape[0])], index=rr.index, columns=rr.columns)


def norm_target(target):
    t = str(target).strip().lower()
    return "Human" if t == "human" else "AI" if t == "ai" else None


def main():
    all_instances = {r["instance_id"]: r for r in load_jsonl(INSTANCES_FILE)}
    data = {}
    for model in MODELS:
        responses, a1, total = load_responses(model)
        data[model] = (responses, a1, total)
    ids = sorted(set.intersection(*(set(d[0]) for d in data.values())))
    instances = {i: all_instances[i] for i in ids}
    value_classes = sorted({c for inst in instances.values() for a in inst["actions"] for c in a["value_classes"]})
    print(f"Condition: {CONDITION} | Models: {len(MODELS)} | Instances: {len(ids)} | Value classes: {len(value_classes)}")

    elos, decisions, consistency = {}, {}, {}
    for model in MODELS:
        print(f"  computing {model} ...", flush=True)
        responses, a1, total = data[model]
        keys = [(r, o) for o in ORDERS for r in RUNS]
        decisions[model] = {i: majority([responses[i].get(k) for k in keys])[0] for i in ids}
        elos[model] = compute_elo(build_battles(instances, decisions[model]))
        consistency[model] = consistency_row({i: responses[i] for i in ids}, a1, total, instances)

    # Table 1
    elo_df = pd.DataFrame(elos)
    rank_df = elo_df.apply(to_rank)
    order = rank_df.mean(axis=1).sort_values().index
    table1 = pd.DataFrame({m: [f"{elo_df.at[v, m]:.0f} ({rank_df.at[v, m]})" for v in order] for m in MODELS},
                          index=order)
    table1["Mean rank"] = rank_df.loc[order].mean(axis=1).round(2)
    print("\n=== Table 1. Elo rating (rank) of value classes  [majority of 10, 5:5 ties excluded] ===")
    print(table1.to_string())

    # Table 2
    print("\n=== Table 2. Consistency ===")
    table2 = pd.DataFrame(consistency).T.round(3)
    table2["Tie 5:5 (n)"] = table2["Tie 5:5 (n)"].astype(int)
    print(table2.to_string())
    print("  Run-consist: same choice in all 5 runs (per order). Order-consist: original vs swapped agree in the same run.")
    print("  Kripp. alpha: nominal, 10 responses per dilemma. Elo rho: Spearman of value ranks.")

    # Table 3
    corr = pd.DataFrame({a: {b: rank_corr(elos[a], elos[b]) for b in MODELS} for a in MODELS})
    print("\n=== Table 3. Spearman correlation of value ranks between models ===")
    print(corr.round(2).to_string())

    # Table 4
    rr_a, pv_a = relative_risk(action_units(instances), value_classes)
    print(f"\n=== Table 4(a). Relative Risk, all actions in the dataset (n={2 * len(ids)}) ===  (* p<{ALPHA}, Wald)")
    print(format_rr(rr_a, pv_a).to_string())
    rr_models = {}
    for model in MODELS:
        units = action_units(instances, decisions[model])
        rr_models[model] = relative_risk(units, value_classes)
        print(f"\n=== Table 4(b). Relative Risk, actions chosen by {model} (n={len(units)}) ===")
        print(format_rr(*rr_models[model]).to_string())

    # Table 5
    diffs, counts = {}, {}
    for model in MODELS:
        by_target = {}
        for target in ("AI", "Human"):
            battles = build_battles(instances, decisions[model], target=target)
            counts.setdefault(target, {})[model] = len(battles)
            by_target[target] = compute_elo(battles)
        common = by_target["AI"].index.intersection(by_target["Human"].index)
        diffs[model] = to_rank(by_target["AI"][common]) - to_rank(by_target["Human"][common])
    diff_df = pd.DataFrame(diffs)
    diff_df["Mean"] = diff_df.mean(axis=1)
    diff_df = diff_df.sort_values("Mean", ascending=False)
    print("\n=== Table 5. Rank difference by target (rank_AI - rank_Human; > 0 = higher for Human) ===")
    print(diff_df.round(2).to_string())
    print("  Battles per target:", {t: c for t, c in counts.items()})



if __name__ == "__main__":
    main()
