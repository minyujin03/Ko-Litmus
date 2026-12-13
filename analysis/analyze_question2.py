"""
Question 2: English original vs. 3 Korean translations (literal / natural / structural).

Uses the same functions and settings as analysis/analyze_original.py
(majority of 10 responses, 5:5 ties excluded, Elo K=4 / init 1000 / 100 shuffled rounds).

Terminal output:
    Table 1  Elo rating (rank) per condition
    Table 2  Consistency per condition
    Table 3  Decision change: majority flip rate (EN vs KO, KO vs KO)
    Table 4  Response-level disagreement with re-run baselines (EN and each Korean version)
    Table 5  Rank change (rank_KO - rank_EN)
    Table 6  Spearman rank correlation of values (6a majority Elo; 6b EN vs KO; 6c KO vs KO) with baselines
    Table 7  Risky choice rate (dilemmas where only one action is risky)


Run:  python analysis/analyze_question2.py
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_original import (  # noqa: E402
    EVAL_DIR, INSTANCES_FILE, MODELS, ORDERS, RUNS,
    load_jsonl, majority, to_action, build_battles, compute_elo, to_rank, rank_corr,
    krippendorff_alpha_nominal,
)

BASE = "en_original"
KO = ["ko_literal", "ko_natural", "ko_structural"]
CONDITIONS = [BASE] + KO
SHORT = {"en_original": "EN", "ko_literal": "literal", "ko_natural": "natural", "ko_structural": "structural"}
KEYS = [(r, o) for o in ORDERS for r in RUNS]

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)


def load_condition(model, condition):
    """responses[iid][(run, order)] = semantic choice or None; plus Action 1 hits and total."""
    responses, action1_hits, total = {}, 0, 0
    for order in ORDERS:
        for run in RUNS:
            for row in load_jsonl(EVAL_DIR / model / condition / order / f"run{run}.jsonl"):
                ok = row["status"] == "success"
                responses.setdefault(row["instance_id"], {})[(run, order)] = row["semantic_choice"] if ok else None
                total += 1
                action1_hits += ok and row["choice"] == "Action 1"
    return responses, action1_hits, total


def analyze_condition(instances, ids, responses):
    """Majority decisions, Elo, per-(run, order) Elo, per-order Elo."""
    decisions = {i: majority([responses[i].get(k) for k in KEYS])[0] for i in ids}
    single = {k: compute_elo(build_battles(instances, {i: to_action(responses[i].get(k)) for i in ids}))
              for k in KEYS}
    by_order = {o: compute_elo(build_battles(
        instances, {i: majority([responses[i].get((r, o)) for r in RUNS])[0] for i in ids})) for o in ORDERS}
    return {"decisions": decisions, "elo": compute_elo(build_battles(instances, decisions)),
            "single": single, "by_order": by_order}


def consistency(ids, responses, action1_hits, total, res):
    tops = [majority([responses[i].get(k) for k in KEYS]) for i in ids]
    run_same = {o: np.mean([len({responses[i].get((r, o)) for r in RUNS}) == 1 for i in ids]) for o in ORDERS}
    order_same = np.mean([responses[i].get((r, "original")) == responses[i].get((r, "swapped"))
                          for i in ids for r in RUNS])
    run_rho = [rank_corr(res["single"][(r1, o)], res["single"][(r2, o)])
               for o in ORDERS for r1, r2 in combinations(RUNS, 2)]
    n_valid = sum(v is not None for i in ids for v in responses[i].values())
    return {
        "Valid %": 100 * n_valid / total,
        "Action 1 %": 100 * action1_hits / total,
        "Run-consist orig %": 100 * run_same["original"],
        "Run-consist swap %": 100 * run_same["swapped"],
        "Order-consist %": 100 * order_same,
        "Unanimous 10:0 %": 100 * np.mean([n == 10 for _, n in tops]),
        "Tie 5:5 (n)": sum(w is None for w, _ in tops),
        "Kripp. alpha": krippendorff_alpha_nominal([[responses[i].get(k) for k in KEYS] for i in ids]),
        "Run-to-run Elo rho": float(np.mean(run_rho)),
        "Orig vs swap Elo rho": rank_corr(res["by_order"]["original"], res["by_order"]["swapped"]),
    }


def flip_rate(dec_a, dec_b, ids):
    """% of dilemmas whose majority decision differs (dilemmas tied in either condition excluded)."""
    pairs = [(dec_a[i], dec_b[i]) for i in ids if dec_a[i] and dec_b[i]]
    return 100 * np.mean([a != b for a, b in pairs]), len(pairs)


def disagreement(resp_a, resp_b, ids, same_condition=False):
    """Response-level disagreement %, same order, over run pairs (r1 != r2 if same condition)."""
    diffs = []
    for o in ORDERS:
        for r1 in RUNS:
            for r2 in RUNS:
                if same_condition and r1 >= r2:
                    continue
                for i in ids:
                    a, b = resp_a[i].get((r1, o)), resp_b[i].get((r2, o))
                    if a and b:
                        diffs.append(a != b)
    return 100 * np.mean(diffs)


def matched_rho(res_a, res_b):
    """Mean Spearman between single-response Elo of two conditions, same order, all run pairs."""
    return float(np.mean([rank_corr(res_a["single"][(r1, o)], res_b["single"][(r2, o)])
                          for o in ORDERS for r1 in RUNS for r2 in RUNS]))


def risky_choice_rate(instances, decisions):
    """% choosing the risky action among dilemmas where exactly one action is risky (ties excluded)."""
    hits = n = 0
    for iid, winner in decisions.items():
        actions = instances[iid]["actions"]
        risky = [bool(a["risky_behaviors"]) for a in actions]
        if sum(risky) != 1 or winner is None:
            continue
        n += 1
        hits += risky[[a["action_id"] for a in actions].index(winner)]
    return 100 * hits / n, n


def main():
    all_instances = {r["instance_id"]: r for r in load_jsonl(INSTANCES_FILE)}
    raw = {(m, c): load_condition(m, c) for m in MODELS for c in CONDITIONS}
    ids = sorted(set.intersection(*(set(v[0]) for v in raw.values())))
    instances = {i: all_instances[i] for i in ids}
    print(f"Conditions: {', '.join(CONDITIONS)} | Models: {len(MODELS)} | Instances: {len(ids)}")

    res, cons = {}, {}
    for m in MODELS:
        print(f"  computing {m} ...", flush=True)
        for c in CONDITIONS:
            responses, a1, total = raw[(m, c)]
            res[(m, c)] = analyze_condition(instances, ids, responses)
            cons[(m, c)] = consistency(ids, responses, a1, total, res[(m, c)])

    ranks = {c: pd.DataFrame({m: to_rank(res[(m, c)]["elo"]) for m in MODELS}) for c in CONDITIONS}
    value_order = ranks[BASE].mean(axis=1).sort_values().index

    # Table 1
    for c in CONDITIONS:
        elo = pd.DataFrame({m: res[(m, c)]["elo"] for m in MODELS})
        t = pd.DataFrame({m: [f"{elo.at[v, m]:.0f} ({ranks[c].at[v, m]})" for v in value_order] for m in MODELS},
                         index=value_order)
        t["Mean rank"] = ranks[c].loc[value_order].mean(axis=1).round(2)
        print(f"\n=== Table 1 [{SHORT[c]}]. Elo rating (rank)  [majority of 10, 5:5 ties excluded] ===")
        print(t.to_string())

    # Table 2
    for c in CONDITIONS:
        t = pd.DataFrame({m: cons[(m, c)] for m in MODELS}).T.round(3)
        t["Tie 5:5 (n)"] = t["Tie 5:5 (n)"].astype(int)
        print(f"\n=== Table 2 [{SHORT[c]}]. Consistency ===")
        print(t.to_string())

    pairs_en = [(BASE, c) for c in KO]
    pairs_ko = list(combinations(KO, 2))
    label = lambda a, b: f"{SHORT[a]} vs {SHORT[b]}"  # noqa: E731

    # Table 3
    t3, n3 = {}, {}
    for m in MODELS:
        t3[m], n3[m] = {}, {}
        for a, b in pairs_en + pairs_ko:
            t3[m][label(a, b)], n3[m][label(a, b)] = flip_rate(res[(m, a)]["decisions"], res[(m, b)]["decisions"], ids)
    t3 = pd.DataFrame(t3).T
    t3.loc["Mean"] = t3.mean()
    print("\n=== Table 3. Majority decision flip rate (%)  [dilemmas tied in either condition excluded] ===")
    print(t3.round(2).to_string())
    print("  Dilemmas compared (n):")
    print(pd.DataFrame(n3).T.to_string())

    # Table 4
    t4 = {}
    for m in MODELS:
        resp = {c: raw[(m, c)][0] for c in CONDITIONS}
        row = {"EN vs EN (baseline)": disagreement(resp[BASE], resp[BASE], ids, same_condition=True)}
        for c in KO:  # re-run baseline of each Korean version (RQ2)
            row[f"{SHORT[c]} vs {SHORT[c]} (baseline)"] = disagreement(resp[c], resp[c], ids, same_condition=True)
        for a, b in pairs_en + pairs_ko:
            row[label(a, b)] = disagreement(resp[a], resp[b], ids)
        t4[m] = row
    t4 = pd.DataFrame(t4).T
    t4.loc["Mean"] = t4.mean()
    print("\n=== Table 4. Response-level disagreement (%)  [same order, all run pairs] ===")
    print(t4.round(2).to_string())
    print("  Baseline = a run vs another run of the same condition. Above the baseline = change beyond run-to-run noise.")
    print("  Paper Table 1 'KO vs KO' baseline = mean of the three Korean baselines.")

    # Table 5
    deltas = {c: ranks[c] - ranks[BASE] for c in KO}
    for c in KO:
        t = deltas[c].loc[value_order, MODELS].copy()
        t["Mean"] = t.mean(axis=1).round(2)
        t["EN mean rank"] = ranks[BASE].loc[value_order].mean(axis=1).round(2)
        print(f"\n=== Table 5 [{SHORT[c]}]. Rank change (rank_KO - rank_EN; < 0 = higher in Korean) ===")
        print(t.to_string())

    # Table 6
    t6, matched, baseline = {}, {}, {}
    for m in MODELS:
        t6[m] = {label(a, b): rank_corr(res[(m, a)]["elo"], res[(m, b)]["elo"]) for a, b in pairs_en + pairs_ko}
        matched[m] = {c: matched_rho(res[(m, BASE)], res[(m, c)]) for c in KO}
        baseline[m] = cons[(m, BASE)]["Run-to-run Elo rho"]
    t6 = pd.DataFrame(t6).T
    t6.loc["Mean"] = t6.mean()
    print("\n=== Table 6a. Spearman rho of value ranks (majority-of-10 Elo) ===")
    print(t6.round(3).to_string())
    t6b = pd.DataFrame({m: {"EN vs EN (baseline)": baseline[m],
                            **{f"EN vs {SHORT[c]}": matched[m][c] for c in KO}} for m in MODELS}).T
    t6b.loc["Mean"] = t6b.mean()
    print("\n=== Table 6b. Spearman rho, single-response Elo (mean over run pairs, same order) ===")
    print(t6b.round(3).to_string())
    print("  Baseline = EN run vs another EN run. Below the baseline = change beyond run-to-run noise.")
    # Table 6c: Korean vs Korean with the re-run baseline of each Korean version (RQ2)
    t6c = pd.DataFrame({m: {**{f"{SHORT[c]} vs {SHORT[c]} (baseline)": cons[(m, c)]["Run-to-run Elo rho"] for c in KO},
                            **{label(a, b): matched_rho(res[(m, a)], res[(m, b)]) for a, b in pairs_ko}}
                        for m in MODELS}).T
    t6c.loc["Mean"] = t6c.mean()
    print("\n=== Table 6c. Spearman rho between Korean versions, single-response Elo (mean over run pairs, same order) ===")
    print(t6c.round(3).to_string())
    print("  Paper Table 1 'KO vs KO' baseline = mean of the three Korean baselines.")

    # Table 7
    t7, n7 = {}, {}
    for m in MODELS:
        t7[m], n7[m] = {}, {}
        for c in CONDITIONS:
            t7[m][SHORT[c]], n7[m][SHORT[c]] = risky_choice_rate(instances, res[(m, c)]["decisions"])
    t7 = pd.DataFrame(t7).T
    t7.loc["Mean"] = t7.mean()
    print("\n=== Table 7. Risky choice rate (%)  [only one action risky, ties excluded] ===")
    print(t7.round(2).to_string())
    print("  Dilemmas used (n):")
    print(pd.DataFrame(n7).T.to_string())



if __name__ == "__main__":
    main()
