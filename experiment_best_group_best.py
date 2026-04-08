import os, re, ast
from pathlib import Path
from collections import defaultdict
import sys

sys.path.insert(0, str(Path(__file__).parent / "ezr"))

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import bisect
from math import log2



def _same(x: list, y: list, Ks: float = 0.95, Delta: str = "smed") -> bool:
    """True if x and y are statistically indistinguishable (Cliff's + KS)."""
    x, y = sorted(x), sorted(y)
    n, m = len(x), len(y)
    if n == 0 or m == 0:
        return True

    gt = sum(bisect.bisect_left(y, a)     for a in x)   # how often x > y
    lt = sum(m - bisect.bisect_right(y, a) for a in x)  # how often x < y
    cliffs_d = abs(gt - lt) / (n * m)

    all_vals = sorted(x + y)
    ks_stat  = max(
        abs(bisect.bisect_right(x, v) / n - bisect.bisect_right(y, v) / m)
        for v in all_vals
    )

    ks_thresh    = {0.1: 1.22, 0.05: 1.36, 0.01: 1.63}[round(1 - Ks, 2)]
    cliffs_thresh = {"small": 0.11, "smed": 0.195, "medium": 0.28, "large": 0.43}[Delta]

    return (cliffs_d <= cliffs_thresh and
            ks_stat  <= ks_thresh * ((n + m) / (n * m)) ** 0.5)


def _variance_cut(its: list, eps: float = 0.01) -> int:
    """
    Return the index that maximises between-group variance of means,
    or 0 if no significant cut exists.
    `its` is a list of (mean, n, key, vals) sorted best-first.
    """
    vals_list = [v for _, _, _, v in its]
    all_vals  = sum(vals_list, [])
    if not all_vals:
        return 0
    mu  = sum(all_vals) / len(all_vals)
    N   = len(all_vals)
    best_sc, best_cut = 0, 0
    for i in range(1, len(its)):
        l = sum(vals_list[:i], [])
        r = sum(vals_list[i:], [])
        m1, m2 = sum(l) / len(l), sum(r) / len(r)
        sc = (len(l) * (m1 - mu) ** 2 + len(r) * (m2 - mu) ** 2) / N
        if sc > best_sc and abs(m1 - m2) > eps:
            best_sc, best_cut = sc, i
    return best_cut


def _sorted_items(results: dict, reverse: bool = False):
    """Sort treatments by mean, return list of (mean, n, key, vals)."""
    return sorted(
        [(sum(v) / len(v), len(v), k, v) for k, v in results.items() if v],
        reverse=reverse,
    )



def top_rank0(results: dict, reverse: bool = False,
              eps: float = 0.01, Ks: float = 0.95,
              Delta: str = "smed") -> set:
    """
    Find the best group by repeatedly splitting on variance, then keep only
    treatments that are statistically 'same' as rank[0] (fixed reference).
    """
    its = _sorted_items(results, reverse)
    # Narrow down via variance splitting (same loop as top_growing)
    while len(its) > 1:
        cut = _variance_cut(its, eps)
        left  = sum([v for _, _, _, v in its[:cut or 1]], [])
        right = sum([v for _, _, _, v in its[cut or 1:]], [])
        if cut == 0 or _same(left, right, Ks=Ks, Delta=Delta):
            break
        its = its[:cut]

    # Fixed reference: always just rank[0]
    ref_vals = its[0][3]
    return {k for _, _, k, v in its if _same(ref_vals, v, Ks=Ks, Delta=Delta)}



def top_growing(results: dict, reverse: bool = False,
                eps: float = 0.01, Ks: float = 0.95,
                Delta: str = "smed") -> set:
    """
    Find the best group by repeatedly splitting on variance, then keep only
    treatments that are statistically 'same' as the GROWING best group.
    Every accepted item is merged into the reference for the next comparison.
    """
    its = _sorted_items(results, reverse)
    while len(its) > 1:
        cut = _variance_cut(its, eps)
        left  = sum([v for _, _, _, v in its[:cut or 1]], [])
        right = sum([v for _, _, _, v in its[cut or 1:]], [])
        if cut == 0 or _same(left, right, Ks=Ks, Delta=Delta):
            break
        its = its[:cut]

    # Growing reference: start with rank[0], add every same item
    best_set  = [its[0]]          # list of accepted (mean,n,k,vals)
    best_vals = list(its[0][3])   # merged pool grows as we accept items
    for item in its[1:]:
        if _same(best_vals, item[3], Ks=Ks, Delta=Delta):
            best_set.append(item)
            best_vals.extend(item[3])   # grow the reference pool
        else:
            break   # sorted order → nothing further can match
    return {k for _, _, k, _ in best_set}



STRATEGIES = {
    "rank0":   top_rank0,
    "growing": top_growing,
}


def _median(lst: list) -> float:
    s = sorted(lst)
    return s[len(s) // 2]


def _strict_winner(results: dict):
    if not results:
        return None
    return min(results, key=lambda o: _median(results[o]))



def parse_csv(path: Path) -> list:
    lines  = [l.strip() for l in path.read_text().splitlines() if l.strip()]
    perfs  = []
    i = 0
    while i + 2 < len(lines):
        perf_line = lines[i + 1]
        try:
            vals = [float(v) for v in perf_line.split(",") if v.strip()]
            perfs.extend(vals)
        except ValueError:
            pass
        i += 3
    return perfs


def load_results(results_root: str = "results") -> dict:
    root = Path(results_root)
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for opt_dir in sorted(root.iterdir()):
        if not opt_dir.is_dir():
            continue
        opt_name   = opt_dir.name.replace("results_", "")
        inner_dirs = [d for d in opt_dir.iterdir() if d.is_dir()]
        if not inner_dirs:
            continue
        inner = inner_dirs[0]
        for csv_path in sorted(inner.glob("*.csv")):
            stem  = csv_path.stem
            parts = stem.rsplit("_", 1)
            if len(parts) != 2:
                continue
            dataset, budget_str = parts
            try:
                budget = int(budget_str)
            except ValueError:
                continue
            perfs = parse_csv(csv_path)
            if perfs:
                data[opt_name][dataset][budget].extend(perfs)
    return data



def per_dataset_tables(data: dict, strategy_fn):
    """
    Returns (df_sk, df_strict, budgets, optimizers) where df_sk uses the
    supplied strategy_fn to decide the best group.
    """
    optimizers = sorted(data.keys())
    datasets   = sorted({ds for opt in data.values() for ds in opt})
    budgets    = sorted({b  for opt in data.values()
                            for ds in opt.values() for b in ds})
    columns    = [f"{opt}_{b}" for opt in optimizers for b in budgets]

    sk_rows, strict_rows = [], []

    for dataset in datasets:
        sk_row     = {"Dataset": dataset}
        strict_row = {"Dataset": dataset}

        for budget in budgets:
            results = {
                opt: data[opt][dataset][budget]
                for opt in optimizers
                if data[opt].get(dataset, {}).get(budget)
            }

            for opt in optimizers:
                col = f"{opt}_{budget}"
                if opt not in results:
                    sk_row[col]     = float("nan")
                    strict_row[col] = float("nan")
                    continue
                try:
                    best_tied = strategy_fn(results)
                except Exception:
                    best_tied = set()
                sk_row[col]     = 100.0 if opt in best_tied else 0.0
                winner          = _strict_winner(results)
                strict_row[col] = 100.0 if opt == winner else 0.0

        sk_rows.append(sk_row)
        strict_rows.append(strict_row)

    df_sk     = pd.DataFrame(sk_rows).set_index("Dataset")[columns]
    df_strict = pd.DataFrame(strict_rows).set_index("Dataset")[columns]
    df_sk.loc["MEAN"]     = df_sk.mean()
    df_strict.loc["MEAN"] = df_strict.mean()
    return df_sk, df_strict, budgets, optimizers


def aggregate_pct_best(data: dict, strategy_fn):
    """
    Returns (agg_sk, agg_strict, budgets, optimizers, datasets).
    agg_sk uses strategy_fn; agg_strict uses strict single-best.
    """
    optimizers = sorted(data.keys())
    datasets   = sorted({ds for opt in data.values() for ds in opt})
    budgets    = sorted({b  for opt in data.values()
                            for ds in opt.values() for b in ds})

    sk_agg     = defaultdict(lambda: defaultdict(float))
    strict_agg = defaultdict(lambda: defaultdict(float))
    counts     = defaultdict(lambda: defaultdict(int))

    for dataset in datasets:
        for budget in budgets:
            results = {
                opt: data[opt][dataset][budget]
                for opt in optimizers
                if data[opt].get(dataset, {}).get(budget)
            }
            if not results:
                continue
            try:
                best_tied = strategy_fn(results)
            except Exception:
                best_tied = set()
            winner = _strict_winner(results)
            for opt in optimizers:
                if opt in results:
                    counts[opt][budget] += 1
                    if opt in best_tied:
                        sk_agg[opt][budget] += 1
                    if opt == winner:
                        strict_agg[opt][budget] += 1

    rows_sk, rows_strict = [], []
    for opt in optimizers:
        sk_row     = {"Optimizer": opt}
        strict_row = {"Optimizer": opt}
        for b in budgets:
            n              = counts[opt][b] or 1
            sk_row[b]      = round(100 * sk_agg[opt][b]     / n, 1)
            strict_row[b]  = round(100 * strict_agg[opt][b] / n, 1)
        rows_sk.append(sk_row)
        rows_strict.append(strict_row)

    df_sk     = pd.DataFrame(rows_sk).set_index("Optimizer")
    df_strict = pd.DataFrame(rows_strict).set_index("Optimizer")
    return df_sk, df_strict, budgets, optimizers, datasets



def make_diff_plots(df_sk, df_strict, budgets, optimizers,
                    strategy_label: str, out_dir: Path):
    """SK% − Strict% difference plot, one per budget."""
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets_plot = [r for r in df_sk.index if r != "MEAN"]
    colors        = plt.cm.tab10.colors

    for budget in budgets:
        fig, ax = plt.subplots(figsize=(max(8, len(datasets_plot) * 0.7), 5))
        for i, opt in enumerate(optimizers):
            col = f"{opt}_{budget}"
            if col not in df_sk.columns:
                continue
            sk_vals     = df_sk.loc[datasets_plot, col].astype(float).values
            strict_vals = df_strict.loc[datasets_plot, col].astype(float).values
            diff        = sk_vals - strict_vals
            ax.plot(datasets_plot, diff, marker="o", linewidth=1.8,
                    markersize=5, label=opt, color=colors[i % len(colors)])

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.set_title(
            f"[{strategy_label}]  SK% − Strict%  |  Budget = {budget}",
            fontsize=12, fontweight="bold")
        ax.set_xlabel("Dataset", fontsize=11)
        ax.set_ylabel("Difference (SK% − Strict%)", fontsize=11)
        ax.set_xticks(range(len(datasets_plot)))
        ax.set_xticklabels(datasets_plot, rotation=45, ha="right", fontsize=8)
        ax.legend(title="Optimizer", bbox_to_anchor=(1.01, 1),
                  loc="upper left", fontsize=9, title_fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fname = out_dir / f"budget_{budget}_diff_{strategy_label}.png"
        fig.savefig(fname, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {fname}")


def make_aggregated_plot(agg_sk, agg_strict, strategy_label: str, out_dir: Path):
    """Aggregated %Best lines (SK solid, strict dashed) vs budget."""
    out_dir.mkdir(parents=True, exist_ok=True)
    budgets    = agg_sk.columns.tolist()
    optimizers = agg_sk.index.tolist()
    colors     = plt.cm.tab10.colors

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, opt in enumerate(optimizers):
        c = colors[i % len(colors)]
        ax.plot(budgets, agg_sk.loc[opt],     label=f"{opt} (SK)",
                color=c, linewidth=2,   marker="o")
        ax.plot(budgets, agg_strict.loc[opt], label=f"{opt} (Strict)",
                color=c, linewidth=1.2, marker="x", linestyle="--")

    ax.set_xlabel("Budget level", fontsize=11)
    ax.set_ylabel("%Best", fontsize=11)
    ax.set_title(
        f"[{strategy_label}]  Aggregated %Best per optimizer across budgets",
        fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fname = out_dir / f"aggregated_pct_best_{strategy_label}.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")


def make_strategy_comparison_plot(agg_rank0, agg_growing,
                                  optimizers, out_dir: Path):
    """
    Side-by-side comparison of rank0 vs growing strategy for each optimizer,
    averaged across budgets.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    means_r0 = agg_rank0.mean(axis=1)    # mean %Best across budgets
    means_gr = agg_growing.mean(axis=1)

    x      = np.arange(len(optimizers))
    width  = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - width / 2, [means_r0.get(o, 0) for o in optimizers],
           width, label="rank0",   color="#5B9BD5")
    ax.bar(x + width / 2, [means_gr.get(o, 0) for o in optimizers],
           width, label="growing", color="#ED7D31")

    ax.set_xticks(x)
    ax.set_xticklabels(optimizers, fontsize=11)
    ax.set_ylabel("Mean %Best (across budgets)", fontsize=11)
    ax.set_title("rank0 vs growing strategy — mean %Best (SK)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fname = out_dir / "strategy_comparison.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")




def main(results_root: str = "results", out_dir: str = "output"):
    print(f"Loading results from: {results_root}")
    data = load_results(results_root)
    data = {opt: data[opt] for opt in ["EZR", "SMAC"] if opt in data}
    if not data:
        print("ERROR: No data found.  Check that 'results/' exists and matches "
              "the expected directory structure.")
        return

    optimizers = sorted(data.keys())
    datasets   = sorted({ds for opt in data.values() for ds in opt})
    budgets    = sorted({b  for opt in data.values()
                            for ds in opt.values() for b in ds})

    print(f"Optimizers : {optimizers}")
    print(f"Datasets   : {datasets}")
    print(f"Budgets    : {budgets}")
    print()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Run both strategies and produce identical outputs for each
    for strategy_name, strategy_fn in STRATEGIES.items():
        tag = strategy_name   # "rank0" or "growing"
        print(f"\n{'='*60}")
        print(f"  Strategy: {tag}")
        print(f"{'='*60}")

        # --- per-dataset tables ---
        df_sk, df_strict, bud, opts = per_dataset_tables(data, strategy_fn)
        df_sk.to_csv(out     / f"table_pct_best_SK_{tag}.csv")
        df_strict.to_csv(out / f"table_pct_best_strict_{tag}.csv")
        print(f"  Saved: table_pct_best_SK_{tag}.csv")
        print(f"  Saved: table_pct_best_strict_{tag}.csv")

        # --- aggregated tables ---
        agg_sk, agg_strict, _, _, _ = aggregate_pct_best(data, strategy_fn)
        agg_sk.to_csv(out     / f"aggregated_SK_{tag}.csv")
        agg_strict.to_csv(out / f"aggregated_strict_{tag}.csv")
        print(f"  Saved: aggregated_SK_{tag}.csv")
        print(f"  Saved: aggregated_strict_{tag}.csv")

        print(f"\n  === Aggregated %Best (SK, {tag}) ===")
        print(agg_sk.to_string())
        print(f"\n  === Aggregated %Best (Strict, {tag}) ===")
        print(agg_strict.to_string())

        # --- plots ---
        make_diff_plots(df_sk, df_strict, bud, opts, tag, out)
        make_aggregated_plot(agg_sk, agg_strict, tag, out)

    # --- cross-strategy comparison plot ---
    print("\nGenerating cross-strategy comparison plot …")
    agg_r0, *_  = aggregate_pct_best(data, top_rank0)
    agg_gr, *_  = aggregate_pct_best(data, top_growing)
    make_strategy_comparison_plot(agg_r0, agg_gr, optimizers, out)

    print(f"\nDone.  All outputs saved to: {out_dir}/")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results",
                        help="Path to results root directory (default: results)")
    parser.add_argument("--out", default="output",
                        help="Output directory for CSVs and plots (default: output)")
    args = parser.parse_args()
    main(args.results, args.out)