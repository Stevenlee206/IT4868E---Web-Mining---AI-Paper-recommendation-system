"""Dot plots comparing the three activity groups for every model."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# One hue, light to dark: the groups are ordered.
GROUP_COLORS = {"light": "#86b6ef", "medium": "#2a78d6", "heavy": "#104281"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def group_dot_plot(summary, groups, models, labels, metric, title, path):
    """One panel per scenario that has the metric; one row per model."""
    scenarios = [s for s in summary if any(metric in m["light"] for m in summary[s].values())]
    figure, axes = plt.subplots(
        1,
        len(scenarios),
        figsize=(5.2 * len(scenarios) + 1.6, 0.42 * len(models) + 1.8),
        sharey=True,
        squeeze=False,
    )
    for axis, scenario in zip(axes[0], scenarios, strict=True):
        for row, model in enumerate(models):
            if model not in summary[scenario]:
                continue
            values = [summary[scenario][model][g.key][metric]["mean"] for g in groups]
            axis.plot([min(values), max(values)], [row, row], color=GRID, linewidth=2, zorder=1)
            for group, value in zip(groups, values, strict=True):
                axis.scatter(
                    value,
                    row,
                    s=64,
                    color=GROUP_COLORS[group.key],
                    edgecolor="white",
                    linewidth=1,
                    zorder=2,
                )
        axis.set_title(f"{scenario}-start", color=INK, fontsize=11)
        axis.set_xlim(left=0)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0][0].set_yticks(range(len(models)), [labels[m] for m in models])
    axes[0][0].invert_yaxis()
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=8,
            color=GROUP_COLORS[g.key],
            label=f"{g.label} ({g.min_saves}–{g.max_saves} bài)",
        )
        for g in groups
    ]
    figure.suptitle(title, color=INK, fontsize=13)
    figure.legend(handles=handles, loc="lower center", ncols=3, frameon=False, labelcolor=MUTED)
    figure.tight_layout(rect=(0, 0.6 / figure.get_figheight(), 1, 1))
    figure.savefig(path, dpi=160)
    plt.close(figure)
