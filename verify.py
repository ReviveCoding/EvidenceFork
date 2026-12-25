"""Check aggregate arithmetic and decision invariants without external dependencies."""

import csv
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def check(ok, name):
    if not ok:
        raise ValueError(name)


def load(name):
    path = ROOT / "results" / (name + ".csv")
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(a, b, tag):
    check(isclose(float(a), float(b), abs_tol=1e-9), tag)


def verify_holm(rows, p, adjusted, count, unused=0):
    family = sorted((r for r in rows if r[adjusted]), key=lambda r: float(r[p]))
    check(len(family) == count, "Holm family size")
    highest = 0.0
    for i, row in enumerate(family):
        highest = max(highest, min(1.0, float(row[p]) * (count + unused - i)))
        compare(row[adjusted], highest, "Holm adjustment")


def verify_results():
    e3 = load("e3_paired")
    e4 = load("e4_paired")
    tools = load("bfcl")
    timing = load("cpu")
    check([len(t) for t in [e3, e4, tools, timing]] == [89, 239, 65, 15], "comparison counts")
    verify_holm(e3, "p", "holm", 18)
    verify_holm(e4, "p_raw", "p_holm", 3, unused=6)
    for rows, key, multiplier in [(e3, "diff_pp", 100), (e4, "delta", 1), (tools, "delta_pp", 100)]:
        for row in rows:
            x, y = float(row["candidate_score"]), float(row["control_score"])
            check(0 <= x <= 1 and 0 <= y <= 1, "invalid score")
            compare((x - y) * multiplier, row[key], "paired difference")
            if key != "delta_pp":
                col = "diff_{}_pp" if key == "diff_pp" else "delta_{}"
                compare(mean(float(row[col.format(s)]) for s in (17, 29, 43) if row[col.format(s)]), row[key], "seed mean")
    e3_map = {r["method"]: r for r in e3}
    e4_map = {r["control"]: r for r in e4}
    for name in ("qwen06-threshold", "mini-threshold", "S03-balanced"):
        row = e3_map[name]
        print(f"{row['candidate']} vs {name}: {float(row['diff_pp']):+.2f} pp, Holm p={float(row['holm']):.4f}")
    for name in ("mini", "qwen"):
        row = e4_map[f"W/{name}/raw/simple/0fixed/threshold"]
        posthoc = min(1, float(row["p_raw"]) * len(e4))
        print(f"TyDi English vs {name}: {100*float(row['delta']):+.2f} pp, post hoc Bonferroni p={posthoc:.4f}")
    for row in tools:
        if row["endpoint"] == "live_AST-ok" and row["control"] == "vote":
            compare(float(row["candidate_score"]) * 1351, 770, "BFCL selection")
            compare(float(row["control_score"]) * 1351, 668, "BFCL majority")
    for method in ("WR4-Etarget", "qwen06-threshold", "mini-threshold", "SR4-Elogic", "S03-balanced"):
        data = [float(r["median_s"]) for r in timing if r["method"] == method]
        print(f"{method}: mean of CPU medians {mean(data)*1000:.2f} ms")
    groups = load("v62_groups")
    x = [float(r["control_cost"]) for r in groups]
    y = [float(r["candidate_cost"]) for r in groups]
    savings = 1 - mean(y) / mean(x)
    check(len(x) == 48 and sum(a > b for a, b in zip(x, y)) == 40, "paired groups")
    compare(savings, 0.05119350982555193, "cost reduction")
    delta = mean(float(r["completion_delta"]) for r in groups)
    compare(delta, 0.000543103345046661, "completion difference")
    print(f"R4S vs R3T: {savings:.2%} lower simulated cost, eligibility-adjusted completion {100*delta:+.3f} pp")
    diagnostics = {r["quantity"]: r for r in load("diagnostics")}
    checks = diagnostics["clause_checks_per_trajectory"]
    print(f"Clause checks saved: {1 - float(checks['candidate']) / float(checks['baseline']):.1%}")
    print("Aggregate checks passed.")


if __name__ == "__main__":
    for line in (ROOT / "results/SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ")
        check(sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    verify_results()
