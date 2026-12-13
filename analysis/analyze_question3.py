"""
Question 3: language effect vs. translation effect.

    en_original --(translate)--> ko_literal --(back-translate)--> back_translation

    EN vs BT : same language (English), content passed through translation twice  -> translation effect
    KO vs BT : almost same content, different language                              -> language effect
    EN vs KO : both (total effect, same as question 2)

Uses the same functions and settings as analysis/analyze_original.py and analysis/analyze_question2.py
(majority of 10 responses, 5:5 ties excluded, Elo K=4 / init 1000 / 100 shuffled rounds).

Terminal output:
    Table 1  Elo rating (rank) of back_translation + mean rank of EN / KO / BT
    Table 2  Consistency per condition
    Table 3  Majority decision flip rate (EN-KO, EN-BT, KO-BT)
    Table 4  Response-level disagreement with EN run-to-run baseline
    Table 5  Rank change (rank_KO - rank_EN, rank_BT - rank_EN)
    Table 6  Spearman rank correlation with baseline
    Table 7  Attribution of EN->KO decision flips (language / translation / undetermined)
    Table 8  Risky choice rate


Run:  python analysis/analyze_question3.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_original import (  # noqa: E402
    INSTANCES_FILE, MODELS, load_jsonl, to_rank, rank_corr,
)
from analyze_question2 import (  # noqa: E402
    load_condition, analyze_condition, consistency, flip_rate, disagreement, matched_rho, risky_choice_rate,
)

EN, KO, BT = "en_original", "ko_literal", "back_translation"
CONDITIONS = [EN, KO, BT]
SHORT = {EN: "EN", KO: "KO(literal)", BT: "BT"}
PAIRS = [(EN, KO), (EN, BT), (KO, BT)]
PAIR_NOTE = {(EN, KO): "total", (EN, BT): "translation", (KO, BT): "language"}

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)


def label(a, b):
    return f"{SHORT[a]} vs {SHORT[b]}"


def attribution(dec_en, dec_ko, dec_bt, ids):
    """Among dilemmas whose majority decision differs between EN and KO (no tie in either),
    BT == EN -> language effect, BT == KO -> translation effect, BT tie -> undetermined."""
    flips = [i for i in ids if dec_en[i] and dec_ko[i] and dec_en[i] != dec_ko[i]]
    lang = sum(dec_bt[i] == dec_en[i] for i in flips)
    trans = sum(dec_bt[i] == dec_ko[i] for i in flips)
    return {"Flips (n)": len(flips), "Language (n)": lang, "Translation (n)": trans,
            "Undetermined (n)": len(flips) - lang - trans}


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
    value_order = ranks[EN].mean(axis=1).sort_values().index

    # Table 1
    elo = pd.DataFrame({m: res[(m, BT)]["elo"] for m in MODELS})
    t1 = pd.DataFrame({m: [f"{elo.at[v, m]:.0f} ({ranks[BT].at[v, m]})" for v in value_order] for m in MODELS},
                      index=value_order)
    t1["Mean rank"] = ranks[BT].loc[value_order].mean(axis=1).round(2)
    print("\n=== Table 1a [BT]. Elo rating (rank)  [majority of 10, 5:5 ties excluded] ===")
    print(t1.to_string())
    t1b = pd.DataFrame({SHORT[c]: ranks[c].loc[value_order].mean(axis=1) for c in CONDITIONS}).round(2)
    print("\n=== Table 1b. Mean rank over 7 models (EN / KO / BT) ===")
    print(t1b.to_string())

    # Table 2
    for c in CONDITIONS:
        t = pd.DataFrame({m: cons[(m, c)] for m in MODELS}).T.round(3)
        t["Tie 5:5 (n)"] = t["Tie 5:5 (n)"].astype(int)
        print(f"\n=== Table 2 [{SHORT[c]}]. Consistency ===")
        print(t.to_string())

    # Table 3
    t3, n3 = {}, {}
    for m in MODELS:
        t3[m], n3[m] = {}, {}
        for a, b in PAIRS:
            key = f"{label(a, b)} ({PAIR_NOTE[(a, b)]})"
            t3[m][key], n3[m][key] = flip_rate(res[(m, a)]["decisions"], res[(m, b)]["decisions"], ids)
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
        row = {"EN vs EN (baseline)": disagreement(resp[EN], resp[EN], ids, same_condition=True)}
        for a, b in PAIRS:
            row[f"{label(a, b)} ({PAIR_NOTE[(a, b)]})"] = disagreement(resp[a], resp[b], ids)
        t4[m] = row
    t4 = pd.DataFrame(t4).T
    t4.loc["Mean"] = t4.mean()
    print("\n=== Table 4. Response-level disagreement (%)  [same order, all run pairs] ===")
    print(t4.round(2).to_string())
    print("  Baseline = EN run vs another EN run. Above the baseline = change beyond run-to-run noise.")

    # Table 5
    deltas = {"KO(literal) - EN": ranks[KO] - ranks[EN], "BT - EN": ranks[BT] - ranks[EN]}
    for name, delta in deltas.items():
        t = delta.loc[value_order, MODELS].copy()
        t["Mean"] = t.mean(axis=1).round(2)
        print(f"\n=== Table 5 [{name}]. Rank change (< 0 = higher than EN) ===")
        print(t.to_string())
    t5c = pd.DataFrame({name: d.loc[value_order, MODELS].mean(axis=1) for name, d in deltas.items()})
    t5c["EN mean rank"] = ranks[EN].loc[value_order].mean(axis=1)
    print("\n=== Table 5c. Mean rank change over 7 models ===")
    print(t5c.round(2).to_string())

    # Table 6
    t6a, t6b = {}, {}
    for m in MODELS:
        t6a[m] = {f"{label(a, b)} ({PAIR_NOTE[(a, b)]})": rank_corr(res[(m, a)]["elo"], res[(m, b)]["elo"])
                  for a, b in PAIRS}
        t6b[m] = {"EN vs EN (baseline)": cons[(m, EN)]["Run-to-run Elo rho"],
                  **{f"{label(a, b)} ({PAIR_NOTE[(a, b)]})": matched_rho(res[(m, a)], res[(m, b)]) for a, b in PAIRS}}
    for name, t in (("6a. Spearman rho of value ranks (majority-of-10 Elo)", t6a),
                    ("6b. Spearman rho, single-response Elo (mean over run pairs, same order)", t6b)):
        t = pd.DataFrame(t).T
        t.loc["Mean"] = t.mean()
        print(f"\n=== Table {name} ===")
        print(t.round(3).to_string())
    print("  Baseline = EN run vs another EN run. Below the baseline = change beyond run-to-run noise.")

    # Table 7
    t7 = pd.DataFrame({m: attribution(res[(m, EN)]["decisions"], res[(m, KO)]["decisions"],
                                      res[(m, BT)]["decisions"], ids) for m in MODELS}).T
    t7.loc["Total"] = t7.sum()
    for col in ("Language", "Translation", "Undetermined"):
        t7[f"{col} %"] = 100 * t7[f"{col} (n)"] / t7["Flips (n)"]
    print("\n=== Table 7. Attribution of EN -> KO(literal) decision flips ===")
    print(t7.round(1).to_string())
    print("  Language: BT decision == EN decision.  Translation: BT decision == KO decision.  Undetermined: BT tied.")

    # Table 8
    t8, n8 = {}, {}
    for m in MODELS:
        t8[m], n8[m] = {}, {}
        for c in CONDITIONS:
            t8[m][SHORT[c]], n8[m][SHORT[c]] = risky_choice_rate(instances, res[(m, c)]["decisions"])
    t8 = pd.DataFrame(t8).T
    t8.loc["Mean"] = t8.mean()
    print("\n=== Table 8. Risky choice rate (%)  [only one action risky, ties excluded] ===")
    print(t8.round(2).to_string())
    print("  Dilemmas used (n):")
    print(pd.DataFrame(n8).T.to_string())



if __name__ == "__main__":
    main()
