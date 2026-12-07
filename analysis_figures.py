"""Publication figures and LaTeX tables for the offline V4 analysis."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from experiment_v4 import METHODS, VERSIONS

LABELS = {"gsm8k": "GSM8K", "hard": "GSM-Hard", "pooled": "Pooled"}
METHOD_LABELS = {"no_tool": "No Tool", "always_tool": "Always Tool", "adaptive_tool": "Adaptive Tool"}
METHOD_COLORS = {"no_tool": "#255683", "always_tool": "#a64a00", "adaptive_tool": "#007969"}
ERROR_LABELS = {
    "gold_observed": "Gold-matching tool result, failed answer",
    "last_turn_length": "Last model turn reached token limit",
    "missing_final": "No valid final answer",
    "calculator_error": "Calculator rejected an expression",
    "other_incorrect": "Other incorrect final answer",
}
ERROR_STYLES = [
    ("#126975", ""),
    ("#9e4600", "///"),
    ("#4964a2", "xx"),
    ("#713763", "\\\\"),
    ("#dbe0e7", ""),
]
PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#59616b",
    "axes.linewidth": 0.7,
    "grid.color": "#dce2e9",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
}


def pooled_accuracy_cost(bootstrap):
    lookup = {
        (r["method"], r["metric"]): r for r in bootstrap
        if r["dataset"] == "pooled" and not r["reference"]
    }
    fig, ax = plt.subplots(figsize=(3.55, 2.65), layout="constrained")
    for method, marker in zip(METHODS, ("o", "s", "^"), strict=True):
        x = lookup[method, "avg_total_tokens"]
        y = lookup[method, "accuracy_pct"]
        color = METHOD_COLORS[method]
        ax.hlines(y["estimate"], x["ci_low"], x["ci_high"], color=color, lw=1)
        ax.vlines(x["estimate"], y["ci_low"], y["ci_high"], color=color, lw=1)
        ax.plot(x["estimate"], y["estimate"], marker=marker, color=color, linestyle="none",
                markersize=5, label=METHOD_LABELS[method])
    ax.set(xlabel="Mean total tokens per question", ylabel="Accuracy (%)")
    ax.margins(x=0.12, y=0.25)
    ax.grid(axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=3,
              handlelength=1.25, columnspacing=0.85)
    return fig


def transition_matrices(tests, n_pairs):
    lookup = {(r["dataset"], r["reference"]): r for r in tests if r["method"] == "adaptive_tool"}
    color = LinearSegmentedColormap.from_list("transition", ["#f0f5fb", "#143553"])
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.05), layout="constrained")
    panels = [(v, reference) for v in VERSIONS for reference in METHODS[:2]]
    for index, ((version, reference), ax) in enumerate(zip(panels, axes, strict=True)):
        r = lookup[version, reference]
        matrix = [[r["wrong_to_wrong"], r["wrong_to_correct"]],
                  [r["correct_to_wrong"], r["correct_to_correct"]]]
        image = ax.pcolormesh([-0.5, 0.5, 1.5], [-0.5, 0.5, 1.5], matrix, cmap=color, vmin=0, vmax=n_pairs)
        ax.invert_yaxis()
        ax.set_aspect("equal")
        for y, row in enumerate(matrix):
            for x, count in enumerate(row):
                ax.text(x, y, str(count), ha="center", va="center",
                        color="white" if count > 0.54 * n_pairs else "#17283b")
        ax.set_xticks([0, 1], ["Wrong", "Correct"])
        ax.set_yticks([0, 1], ["Wrong", "Correct"] if index in (0, 2) else [])
        ax.tick_params(length=0, labelsize=8)
        ax.set_xlabel("Adaptive Tool")
        ax.text(0.5, 1.09, LABELS[version], transform=ax.transAxes, ha="center", fontsize=8)
        ax.set_ylabel(METHOD_LABELS[reference])
        for spine in ax.spines.values():
            spine.set_visible(False)
    scale = fig.colorbar(image, ax=axes, label="Questions", shrink=0.68, ticks=[0, n_pairs // 2, n_pairs])
    scale.solids.set_rasterized(False)
    return fig


def error_breakdown_chart(breakdown):
    lookup = {(r["dataset"], r["method"], r["category"]): r["count"] for r in breakdown}
    visible = [category for category in ERROR_LABELS
               if any(r["category"] == category and r["count"] for r in breakdown)]
    styles = dict(zip(ERROR_LABELS, ERROR_STYLES, strict=True))
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.4), sharex=True, layout="constrained")
    for version, ax in zip(VERSIONS, axes, strict=True):
        for y, method in enumerate(reversed(METHODS)):
            left = 0
            for category in visible:
                count = lookup[version, method, category]
                if count:
                    color, hatch = styles[category]
                    ax.barh(y, count, left=left, color=color, hatch=hatch,
                            edgecolor="#ffffff", linewidth=0.65, height=0.59)
                    left += count
            ax.annotate(str(left), (left, y), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=8)
        ax.set_yticks(range(len(METHODS)), [METHOD_LABELS[m] for m in reversed(METHODS)])
        ax.set_xlabel(f"Incorrect answers ({LABELS[version]})")
        ax.set_axisbelow(True)
        ax.grid(axis="x")
    xmax = max(sum(lookup[v, m, category] for category in ERROR_LABELS) for v in VERSIONS for m in METHODS)
    axes[0].set_xlim(0, max(1, xmax * 1.13))
    handles = [Patch(facecolor=styles[k][0], hatch=styles[k][1], edgecolor="white",
                     label=ERROR_LABELS[k]) for k in visible]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, columnspacing=1.4)
    return fig


def make_figures(directory, bootstrap, tests, breakdown, n_pairs):
    directory.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        for name, plot, values in (
            ("accuracy_vs_tokens", pooled_accuracy_cost, (bootstrap,)),
            ("paired_transitions", transition_matrices, (tests, n_pairs)),
            ("error_breakdown", error_breakdown_chart, (breakdown,)),
        ):
            figure = plot(*values)
            figure.savefig(directory / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
            figure.savefig(directory / f"{name}.png")
            plt.close(figure)


def write_latex(path, alignment, headings, rows, caption, label, wide=False):
    env = "table*" if wide else "table"
    content = [rf"\begin{{{env}}}[t]", r"\centering", r"\small", r"\begin{tabular}{" + alignment + "}",
               r"\toprule", " & ".join(headings) + r" \\", r"\midrule"]
    content.extend(" & ".join(str(value) for value in row) + r" \\" for row in rows)
    content += [r"\bottomrule", r"\end{tabular}", r"\caption{" + caption + "}",
                r"\label{" + label + "}", rf"\end{{{env}}}", ""]
    path.write_text("\n".join(content), encoding="utf-8", newline="\n")


def write_latex_tables(out, summary, bootstrap, tests, routing, breakdown, draws):
    accuracy_ci = {
        (r["dataset"], r["method"]): r for r in bootstrap
        if r["metric"] == "accuracy_pct" and not r["reference"]
    }
    main = []
    for r in summary:
        dataset, method = r["dataset"], r["method"]
        ci = accuracy_ci[dataset, method]
        main.append([LABELS[dataset], METHOD_LABELS[method], f'{r["accuracy_pct"]:.1f}',
                     f'[{ci["ci_low"]:.1f}, {ci["ci_high"]:.1f}]', f'{r["avg_total_tokens"]:.1f}'])
    write_latex(out / "table_main.tex", "llrrr",
                ["Dataset", "Method", r"Acc. (\%)", r"95\% CI", "Tokens"], main,
                r"Formal V4 results on 100 question pairs. Dataset rows contain 100 questions and pooled rows contain 200. "
                f"Accuracy intervals use {draws:,} pair-level bootstrap draws.", "tab:v4-results")
    paired = []
    for r in tests:
        paired.append([LABELS[r["dataset"]], f'{METHOD_LABELS[r["reference"]]} $\\to$ {METHOD_LABELS[r["method"]]}',
                       r["wrong_to_correct"], r["correct_to_wrong"], f'{r["p_two_sided"]:.4f}'])
    write_latex(out / "table_paired_tests.tex", "llrrr",
                ["Dataset", "Contrast", r"$W\to C$", r"$C\to W$", r"$p$"], paired,
                r"Paired correctness transitions and two-sided exploratory tests. Dataset rows use exact McNemar tests. "
                r"Pooled rows use an exact sign-flip test with one shared label swap per question pair. "
                r"Reported $p$-values are unadjusted.", "tab:v4-paired", wide=True)
    policy_labels = {"random_fixed_k_expected": "Random (expected)", "adaptive_offline_replay": "Adaptive (replay)",
                     "adaptive_actual": "Adaptive (actual)"}
    policies = [
        [LABELS[r["dataset"]], policy_labels[r["policy"]], f'{r["tool_open_pct"]:.1f}',
         f'{r["accuracy_pct"]:.2f}', f'{r["avg_total_tokens"]:.2f}'] for r in routing
    ]
    write_latex(out / "table_random_routing.tex", "llrrr",
                ["Dataset", "Policy", r"Open (\%)", r"Acc. (\%)", "Tokens"], policies,
                r"Random routing uses the same exact number of tool-open questions as Adaptive Tool in each dataset. "
                r"Random and Adaptive replay select saved baseline answers. Adaptive actual uses the separately logged V4 run.",
                "tab:v4-routing")
    zero_categories = [
        label for category, label in ERROR_LABELS.items()
        if not any(r["category"] == category and r["count"] for r in breakdown)
    ]
    omitted = f" Categories with zero primary cases are omitted: {', '.join(zero_categories)}." if zero_categories else ""
    figures = [
        ("accuracy_vs_tokens", r"\columnwidth",
         r"Pooled accuracy and mean total tokens per question over 200 questions from 100 pairs. "
         r"Bars show marginal 95\% percentile intervals from pair-level bootstrap resampling."),
        ("paired_transitions", r"\textwidth",
         r"Paired correctness by dataset (100 questions each). Rows are the indicated baseline outcomes "
         r"and columns are Adaptive Tool outcomes."),
        ("error_breakdown", r"\textwidth",
         r"Counts of primary trace categories among incorrect formal V4 answers (100 questions per dataset and method). "
         r"Priority runs from gold-matching tool result to last-turn length limit, missing valid final, calculator rejection, "
         r"and other incorrect final. Categories summarize recorded evidence." + omitted),
    ]
    includes = []
    for name, width, caption in figures:
        environment = "figure" if width == r"\columnwidth" else "figure*"
        includes.extend([rf"\begin{{{environment}}}[t]", r"\centering",
                         rf"\includegraphics[width={width}]{{figures/{name}.pdf}}",
                         rf"\caption{{{caption}}}", rf"\label{{fig:v4-{name}}}",
                         rf"\end{{{environment}}}", ""])
    (out / "figures" / "latex_includes.tex").write_text("\n".join(includes), encoding="utf-8", newline="\n")
