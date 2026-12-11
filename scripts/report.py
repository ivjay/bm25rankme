"""Turn the evaluation output in results/ into charts and a written analysis.

    python scripts/report.py

Reads results/<dataset>.json and results/<dataset>_per_query.json (both written by
scripts/evaluate.py) and writes results/figures/*.png and results/ANALYSIS.md.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from bookir.analysis import Comparison, compare, paired_deltas
from bookir.datasets import BEIR, REPO_ROOT

RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRIC = "nDCG@10"

# One colour per pipeline, the same in every chart.
COLOURS = {"bm25": "#257de0", "dense": "#f47230", "hybrid": "#00b894", "hybrid+rerank": "#f2a600"}
BETTER, TIE, WORSE = "#257de0", "#d6d6d6", "#ec4647"
INK, INK_SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# (candidate, baseline): each pair isolates what one added stage changes.
PAIRS = [("dense", "bm25"), ("hybrid", "bm25"), ("hybrid", "dense"), ("hybrid+rerank", "hybrid")]

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_SOFT,
        "axes.edgecolor": AXIS,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def load() -> dict[str, dict]:
    """Every dataset that has both result files, keyed by name."""
    data = {}
    for name in sorted(BEIR):
        summary, detail = RESULTS_DIR / f"{name}.json", RESULTS_DIR / f"{name}_per_query.json"
        if summary.exists() and detail.exists():
            ablations = RESULTS_DIR / f"{name}_ablations.json"
            data[name] = {
                "summary": json.loads(summary.read_text(encoding="utf-8")),
                "detail": json.loads(detail.read_text(encoding="utf-8")),
                # Written by scripts/ablate.py; the sections that need it are skipped without it.
                "ablations": json.loads(ablations.read_text(encoding="utf-8")) if ablations.exists() else {},
            }
    if not data:
        raise SystemExit("no results found; run scripts/evaluate.py first")
    return data


def metric_by_query(detail: dict, pipeline: str) -> dict[str, float]:
    return {qid: scores[METRIC] for qid, scores in detail["scores"][pipeline].items()}


def comparisons(detail: dict) -> dict[tuple[str, str], Comparison]:
    available = detail["scores"]
    return {
        (cand, base): compare(metric_by_query(detail, cand), metric_by_query(detail, base))
        for cand, base in PAIRS
        if cand in available and base in available
    }


def title(ax, name: str, summary: dict) -> None:
    ax.set_title(
        f"{name}  ({summary['documents']:,} docs, {summary['queries']} queries)",
        loc="left", fontsize=10, color=INK, pad=10,
    )


def chart_scores(data: dict) -> None:
    fig, axes = plt.subplots(1, len(data), figsize=(5.2 * len(data), 2.6), squeeze=False)
    for ax, (name, d) in zip(axes[0], data.items()):
        rows = d["summary"]["results"][::-1]  # first pipeline at the top
        values = [r[METRIC] for r in rows]
        bars = ax.barh([r["pipeline"] for r in rows], values, height=0.55, color=[COLOURS[r["pipeline"]] for r in rows])
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=4, color=INK)
        # Each dataset keeps its own scale: SciFact and NFCorpus differ by a factor of two.
        ax.set_xlim(0, max(values) * 1.15)
        ax.set_xlabel(METRIC)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        title(ax, name, d["summary"])
    fig.tight_layout(w_pad=3)
    fig.savefig(FIGURES_DIR / "scores.png")
    plt.close(fig)


def chart_tradeoff(data: dict) -> None:
    fig, axes = plt.subplots(1, len(data), figsize=(5.2 * len(data), 3.3), squeeze=False)
    for ax, (name, d) in zip(axes[0], data.items()):
        rows = d["summary"]["results"]
        values = [r[METRIC] for r in rows]
        spread = max(values) - min(values) or 0.01
        for r in rows:
            ax.scatter(
                r["ms_per_query"], r[METRIC], s=80, color=COLOURS[r["pipeline"]],
                edgecolor="white", linewidth=2, zorder=3,
            )
            ax.annotate(
                r["pipeline"], (r["ms_per_query"], r[METRIC]),
                textcoords="offset points", xytext=(0, 9), ha="center", color=INK, fontsize=9,
            )
        ax.set_xscale("log")
        ax.set_xlim(min(r["ms_per_query"] for r in rows) / 3, max(r["ms_per_query"] for r in rows) * 4)
        ax.set_ylim(min(values) - spread * 0.25, max(values) + spread * 0.45)
        ax.set_xlabel("latency, ms per query (log scale)")
        ax.set_ylabel(METRIC)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        title(ax, name, d["summary"])
    fig.tight_layout(w_pad=3)
    fig.savefig(FIGURES_DIR / "tradeoff.png")
    plt.close(fig)


def chart_per_query(data: dict, results: dict) -> None:
    fig, axes = plt.subplots(1, len(data), figsize=(5.6 * len(data), 2.9), squeeze=False)
    for ax, (name, d) in zip(axes[0], data.items()):
        pairs = list(results[name].items())[::-1]
        labels = [f"{cand}\nvs {base}" for (cand, base), _ in pairs]
        left = [0] * len(pairs)
        for key, colour, text_colour, legend in (
            ("wins", BETTER, "white", "better"),
            ("ties", TIE, INK, "same"),
            ("losses", WORSE, "white", "worse"),
        ):
            counts = [getattr(c, key) for _, c in pairs]
            # White edges leave a visible gap between neighbouring segments.
            bars = ax.barh(labels, counts, left=left, height=0.6, color=colour, edgecolor="white", linewidth=2, label=legend)
            ax.bar_label(bars, labels=[str(n) if n >= 12 else "" for n in counts], label_type="center", color=text_colour, fontsize=9)
            left = [a + b for a, b in zip(left, counts)]
        ax.set_xlim(0, max(left))
        ax.set_xlabel(f"queries, by change in {METRIC}")
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.spines["left"].set_visible(False)
        title(ax, name, d["summary"])
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(w_pad=3)
    fig.savefig(FIGURES_DIR / "per_query.png")
    plt.close(fig)


SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#519ced", "#0e3d7e"])


def chart_bm25_grid(data: dict) -> bool:
    grids = {name: d["summary"]["bm25"].get("grid") for name, d in data.items()}
    grids = {name: grid for name, grid in grids.items() if grid}
    if not grids:
        return False
    fig, axes = plt.subplots(1, len(grids), figsize=(4.6 * len(grids), 3.2), squeeze=False)
    for ax, (name, grid) in zip(axes[0], grids.items()):
        k1s = sorted({g["k1"] for g in grid})
        bs = sorted({g["b"] for g in grid})
        cells = {(g["k1"], g["b"]): g["nDCG@10"] for g in grid}
        matrix = [[cells[(k1, b)] for b in bs] for k1 in k1s]
        low, high = min(cells.values()), max(cells.values())
        ax.imshow(matrix, cmap=SEQUENTIAL, vmin=low, vmax=high, aspect="auto")
        for row, k1 in enumerate(k1s):
            for col, b in enumerate(bs):
                value = cells[(k1, b)]
                dark = (value - low) / ((high - low) or 1) > 0.55
                ax.text(col, row, f"{value:.3f}", ha="center", va="center", fontsize=8.5, color="white" if dark else INK)
        ax.set_xticks(range(len(bs)), [str(b) for b in bs])
        ax.set_yticks(range(len(k1s)), [str(k) for k in k1s])
        ax.set_xlabel("b (length normalisation)")
        ax.set_ylabel("k1 (term-frequency saturation)")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{name}: {METRIC} on the tuning split (range {high - low:.3f})", loc="left", fontsize=10, pad=10)
    fig.tight_layout(w_pad=3)
    fig.savefig(FIGURES_DIR / "bm25_grid.png")
    plt.close(fig)
    return True


def line_panel(ax, xs, ys, xlabel: str, default, default_label: str) -> None:
    ax.plot(xs, ys, color=COLOURS["hybrid"], linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.5)
    spread = (max(ys) - min(ys)) or 0.01
    ax.set_ylim(min(ys) - spread * 0.25, max(ys) + spread * 0.35)
    if default in xs:
        y = ys[xs.index(default)]
        ax.annotate(
            f"{default_label}\n{y:.3f}", (default, y), textcoords="offset points", xytext=(0, 10),
            ha="center", fontsize=8.5, color=INK,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(METRIC)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_ablations(data: dict) -> bool:
    usable = {n: d for n, d in data.items() if d["ablations"].get("bm25_weight") and d["ablations"].get("rerank_depth")}
    if not usable:
        return False
    fig, axes = plt.subplots(2, len(usable), figsize=(5.2 * len(usable), 5.6), squeeze=False)
    for col, (name, d) in enumerate(usable.items()):
        weights = d["ablations"]["bm25_weight"]
        line_panel(
            axes[0][col], [w["weight"] for w in weights], [w[METRIC] for w in weights],
            "weight on BM25 in the fusion (0 = dense only, 1 = BM25 only)", 0.5, "default",
        )
        title(axes[0][col], name, d["summary"])
        depths = d["ablations"]["rerank_depth"]
        line_panel(
            axes[1][col], [x["depth"] for x in depths], [x[METRIC] for x in depths],
            "documents reranked per query (0 = no reranking)", 50, "default",
        )
    fig.tight_layout(w_pad=3, h_pad=2.5)
    fig.savefig(FIGURES_DIR / "ablations.png")
    plt.close(fig)
    return True


def chart_breakdown(data: dict) -> bool:
    usable = {n: d for n, d in data.items() if d["ablations"].get("by_term_overlap")}
    if not usable:
        return False
    fig, axes = plt.subplots(2, len(usable), figsize=(5.6 * len(usable), 5.8), squeeze=False)
    for col, (name, d) in enumerate(usable.items()):
        pipelines = [r["pipeline"] for r in d["summary"]["results"]]
        for row, (key, xlabel) in enumerate(
            (("by_term_overlap", "share of query terms that appear in a relevant document"),
             ("by_query_length", "query length after stopword removal"))
        ):
            ax = axes[row][col]
            buckets = [b for b in d["ablations"][key] if b["queries"]]
            width = 0.8 / len(pipelines)
            for i, pipeline in enumerate(pipelines):
                xs = [j + (i - (len(pipelines) - 1) / 2) * width for j in range(len(buckets))]
                # A white edge keeps neighbouring bars visibly apart.
                ax.bar(xs, [b[pipeline] for b in buckets], width=width, color=COLOURS[pipeline], edgecolor="white", linewidth=1.5, label=pipeline)
            ax.set_xticks(range(len(buckets)), [f"{b['bucket']}\nn={b['queries']}" for b in buckets])
            ax.tick_params(axis="x", length=0, labelcolor=INK)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(METRIC)
            ax.yaxis.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            if row == 0:
                title(ax, name, d["summary"])
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(w_pad=3, h_pad=2.5)
    fig.savefig(FIGURES_DIR / "breakdown.png")
    plt.close(fig)
    return True


def ablation_sections(name: str, d: dict) -> list[str]:
    ab, out = d["ablations"], []
    pipelines = [r["pipeline"] for r in d["summary"]["results"]]
    grid = d["summary"]["bm25"].get("grid")
    if grid:
        best = max(grid, key=lambda g: g[METRIC])
        worst = min(grid, key=lambda g: g[METRIC])
        out += [
            "", "### BM25 parameters", "",
            f"Across {len(grid)} settings of k1 and b on the tuning split, {METRIC} ranged from {worst[METRIC]:.4f} "
            f"to {best[METRIC]:.4f} (best at k1={best['k1']}, b={best['b']}).",
        ]
    for key, label, column in (("by_term_overlap", "Share of query terms found in a relevant document", "Overlap"),
                               ("by_query_length", "Query length", "Length")):
        if not ab.get(key):
            continue
        out += ["", f"### {label}", "", f"| {column} | Queries | " + " | ".join(pipelines) + " |", "|---|---:|" + "---:|" * len(pipelines)]
        for b in ab[key]:
            cells = " | ".join("n/a" if b[p] is None else f"{b[p]:.3f}" for p in pipelines)
            out.append(f"| {b['bucket']} | {b['queries']} | {cells} |")
    if ab.get("bm25_weight"):
        out += [
            "", "### Fusion weight", "",
            "At a weight of 1 the dense list still fills in behind BM25's results, so that row can differ from",
            "BM25 alone on queries where BM25 returns fewer than ten documents.",
            "", "| Weight on BM25 | " + METRIC + " |", "|---:|---:|",
        ]
        out += [f"| {w['weight']:.1f} | {w[METRIC]:.4f} |" for w in ab["bm25_weight"]]
        out += ["", "| RRF constant k | " + METRIC + " |", "|---:|---:|"]
        out += [f"| {r['k']} | {r[METRIC]:.4f} |" for r in ab["rrf_k"]]
    if ab.get("rerank_depth"):
        out += ["", "### Rerank depth", "", "| Documents reranked | " + METRIC + " |", "|---:|---:|"]
        out += [f"| {r['depth']} | {r[METRIC]:.4f} |" for r in ab["rerank_depth"]]
    if "missed_by_all" in ab:
        missed = ab["missed_by_all"]
        out += ["", "### Queries every pipeline missed", "",
                f"{len(missed)} of {d['summary']['queries']} queries have no relevant document in any pipeline's top 10."]
        if missed:
            out += ["", "| Query | Term overlap | A relevant document | Retrieved first by hybrid |", "|---|---:|---|---|"]
            out += [
                f"| {cell(m['query'])} | {m['term_overlap']:.2f} | {cell('; '.join(m['relevant']))} | {cell(m['retrieved_first'])} |"
                for m in missed[:12]
            ]
    return out


def extremes(detail: dict, cand: str, base: str, count: int = 5) -> tuple[list, list]:
    deltas = paired_deltas(metric_by_query(detail, cand), metric_by_query(detail, base))
    ranked = sorted(deltas.items(), key=lambda item: item[1])
    worst = [(detail["queries"][q], d) for q, d in ranked[:count] if d < 0]
    best = [(detail["queries"][q], d) for q, d in ranked[::-1][:count] if d > 0]
    return best, worst


def cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def write_analysis(data: dict, results: dict, extra_figures: list[tuple[str, str]]) -> None:
    out = [
        "# Evaluation analysis",
        "",
        "Generated by `python scripts/report.py` from the files in this directory. Do not edit by hand.",
        "",
        f"All per-query comparisons use {METRIC}. The interval is a 95% paired bootstrap over queries",
        "(10,000 resamples). A difference is called significant when the interval excludes zero.",
        "",
        "![nDCG@10 by pipeline](figures/scores.png)",
        "",
        "![Accuracy against latency](figures/tradeoff.png)",
        "",
        "![Queries improved and harmed by each stage](figures/per_query.png)",
    ]
    for caption, filename in extra_figures:
        out += ["", f"![{caption}](figures/{filename})"]
    for name, d in data.items():
        summary, detail = d["summary"], d["detail"]
        out += ["", f"## {name}", "", f"{summary['documents']:,} documents, {summary['queries']} test queries.", ""]
        out += ["| Pipeline | nDCG@10 | Recall@100 | MRR@10 | MAP@100 | ms/query |", "|---|---:|---:|---:|---:|---:|"]
        for r in summary["results"]:
            out.append(
                f"| {r['pipeline']} | {r['nDCG@10']:.4f} | {r['Recall@100']:.4f} | {r['MRR@10']:.4f} "
                f"| {r['MAP']:.4f} | {r['ms_per_query']:.1f} |"
            )
        out += ["", "### What each stage changes", ""]
        out += ["| Comparison | Better | Same | Worse | Mean change | 95% interval | Significant |", "|---|---:|---:|---:|---:|---|---|"]
        for (cand, base), c in results[name].items():
            out.append(
                f"| {cand} vs {base} | {c.wins} | {c.ties} | {c.losses} | {c.mean_delta:+.4f} "
                f"| {c.ci_low:+.4f} to {c.ci_high:+.4f} | {'yes' if c.significant else 'no'} |"
            )
        for cand, base in (("hybrid", "bm25"), ("hybrid+rerank", "hybrid")):
            if (cand, base) not in results[name]:
                continue
            best, worst = extremes(detail, cand, base)
            for heading, rows in ((f"Largest gains: {cand} over {base}", best), (f"Largest losses: {cand} against {base}", worst)):
                if not rows:
                    continue
                out += ["", f"### {heading}", "", "| Query | Change |", "|---|---:|"]
                out += [f"| {cell(query)} | {delta:+.3f} |" for query, delta in rows]
        out += ablation_sections(name, d)
    (RESULTS_DIR / "ANALYSIS.md").write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    data = load()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = {name: comparisons(d["detail"]) for name, d in data.items()}
    chart_scores(data)
    chart_tradeoff(data)
    chart_per_query(data, results)
    extra = [
        (caption, filename)
        for made, caption, filename in (
            (chart_breakdown(data), "Scores by term overlap and query length", "breakdown.png"),
            (chart_ablations(data), "Fusion weight and rerank depth", "ablations.png"),
            (chart_bm25_grid(data), "BM25 parameter grid", "bm25_grid.png"),
        )
        if made
    ]
    write_analysis(data, results, extra)
    for name, pairs in results.items():
        for (cand, base), c in pairs.items():
            print(f"{name}: {cand} vs {base}: {c.wins}/{c.ties}/{c.losses}, mean {c.mean_delta:+.4f} [{c.ci_low:+.4f}, {c.ci_high:+.4f}]")
    print(f"wrote {FIGURES_DIR.relative_to(REPO_ROOT)} and results/ANALYSIS.md")


if __name__ == "__main__":
    main()
