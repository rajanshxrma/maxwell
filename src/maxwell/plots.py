"""Benchmark chart: neural decoder vs MWPM logical error rate across a noise sweep."""

from __future__ import annotations

from pathlib import Path

# Chart palette
_SURFACE = "#fcfcfb"
_INK_PRIMARY = "#0b0b0b"
_INK_SECONDARY = "#52514e"
_INK_MUTED = "#898781"
_GRID = "#e1e0d9"
_SPINE = "#c3c2b7"
_MWPM_COLOR = "#2a78d6"
_NEURAL_COLOR = "#1baf7a"


def plot_comparison(report: dict, out_path: Path) -> None:
    """Render the MWPM-vs-neural logical error rate sweep as a log-log PNG."""
    import matplotlib.pyplot as plt

    results = sorted(report["results"], key=lambda row: row["physical_error_rate"])
    p = [row["physical_error_rate"] for row in results]
    mwpm_ler = [row["mwpm_logical_error_rate"] for row in results]
    neural_ler = [row["neural_logical_error_rate"] for row in results]

    fig, ax = plt.subplots(figsize=(7, 4.6), facecolor=_SURFACE)
    ax.set_facecolor(_SURFACE)

    ax.grid(True, which="both", color=_GRID, linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)

    line_kwargs = dict(
        linewidth=2,
        marker="o",
        markersize=7,
        markeredgewidth=1.5,
        markeredgecolor=_SURFACE,
        zorder=3,
    )
    ax.plot(p, mwpm_ler, color=_MWPM_COLOR, **line_kwargs)
    ax.plot(p, neural_ler, color=_NEURAL_COLOR, **line_kwargs)

    ax.set_xscale("log")
    ax.set_yscale("log")

    # Direct-label each curve at the right edge and offset vertically if they collide.
    label_kwargs = dict(
        fontsize=9,
        color=_INK_PRIMARY,
        va="center",
        ha="left",
        textcoords="offset points",
        zorder=4,
    )
    if p:
        endpoints = sorted(
            [("MWPM", mwpm_ler[-1]), ("neural", neural_ler[-1])],
            key=lambda pair: pair[1],
        )
        (lower_name, lower_y), (upper_name, upper_y) = endpoints
        # If the endpoints are within ~1.6x on the log axis, split them apart.
        collides = upper_y > 0 and lower_y > 0 and upper_y / lower_y < 1.6
        lower_dy, upper_dy = (-7, 7) if collides else (0, 0)
        ax.annotate(
            lower_name, xy=(p[-1], lower_y), xytext=(6, lower_dy), **label_kwargs
        )
        ax.annotate(
            upper_name, xy=(p[-1], upper_y), xytext=(6, upper_dy), **label_kwargs
        )

    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_color(_SPINE)

    ax.tick_params(axis="both", which="both", colors=_INK_MUTED, labelsize=9)

    ax.set_xlabel("physical error rate", fontsize=10, color=_INK_SECONDARY)
    ax.set_ylabel("logical error rate", fontsize=10, color=_INK_SECONDARY)

    ax.set_title(
        f"Surface code d={report['distance']}: neural decoder vs MWPM",
        loc="left",
        fontsize=13,
        color=_INK_PRIMARY,
    )

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
