"""Draw six graphs from the numerical results of the energy analysis.

All dependencies are in the project requirements. Print copies in graphs/ are
preserved. Newly drawn versions use a larger canvas for notebook and web use.
"""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


BLUE, TEAL, RUST = "#0064C9", "#00796B", "#B84A00"
INK, MUTED, GRID = "#102F4C", "#395B74", "#DAE5EF"
DRAW = {
    "font.family": "DejaVu Sans", "font.size": 11, "axes.labelsize": 11.5,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#96AFC0",
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "axes.labelpad": 8, "xtick.color": MUTED,
    "ytick.color": MUTED, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.pad": 5,
    "ytick.major.pad": 5, "legend.frameon": False, "legend.fontsize": 11,
    "pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "phase-energy-2026",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
}
FILES = (
    "01-time-and-energy", "02-call-position", "03-reading-budget",
    "04-context-length", "05-gpu-transfer", "06-token-counts",
)
CALLS = "M. H. Sreenivasa, https://github.com/MEKHALA/cached-context-energy (CC BY 4.0)"
JOBS = "N. Deng et al., https://github.com/MichiganNLP/language-energy-divide (CC BY-SA 4.0)"


def read(folder, name):
    return pd.read_csv(folder / f"{name}.csv", float_precision="round_trip")


def canvas(height=3.85, bounds=(0.137, 0.192, 0.835, 0.647)):
    fig = plt.figure(figsize=(7.50, height))
    ax = fig.add_axes(bounds)
    ax.grid(axis="y", color=GRID, lw=0.9)
    return fig, ax


def key(ax):
    ax.legend(loc="lower center", ncol=2, handlelength=2.2, handletextpad=.55,
              bbox_to_anchor=(.5, 1.025), borderaxespad=0, columnspacing=2.3)


def save(fig, folder, number, title):
    """Set attribution, suppress export dates, and retain marker vectors."""
    source = {3: f"{CALLS} and {JOBS}", 6: JOBS}.get(number, CALLS)
    subtitle = f"Adapted from {source}. Figure licensed under CC BY-SA 4.0."
    title = f"Figure {number}. {title}"
    dest = folder / FILES[number - 1]
    fig.savefig(dest.with_suffix(".pdf"), metadata={
        "Title": title, "Subject": subtitle, "CreationDate": None})
    fig.savefig(dest.with_suffix(".svg"), metadata={
        "Title": title, "Description": subtitle, "Date": None})
    fig.savefig(dest.with_suffix(".png"), dpi=162, metadata={
        "Title": title, "Description": subtitle})
    plt.close(fig)


def time_and_energy(data, out):
    """Fig. 1. Plot 100(A/E − t/T) against 100t/T and mark two consecutive calls."""
    c = data.loc[data.month.eq("November")].set_index("key")
    assert len(c) == 297 and c.index.is_unique
    time = 100 * c.part_seconds / c.seconds
    gap = 100 * c.part_joules / c.joules - time
    assert (gap.gt(0).sum(), gap.lt(0).sum()) == (28, 269)
    fig, ax = canvas(3.98, (.095, .187, .862, .668))
    ax.set(xlim=(0, 100), ylim=(-22.5, 17.5), xticks=np.arange(0, 101, 20),
           yticks=[-20, -10, 0, 10], xlabel="Share of time before the first token (%)")
    ax.set_title("Energy share minus time share (percentage points)",
                 loc="left", weight="bold", size=12, pad=13)
    ax.axhspan(0, 17.5, fc="#F1F7FE", zorder=-2)
    ax.axhspan(-22.5, 0, fc="#FFF7EE", zorder=-2)
    ax.axhline(0, color=MUTED, ls=(0, (4, 2.4)), lw=1.3)
    for mask, color, symbol in [(gap.gt(0), BLUE, "D"), (gap.lt(0), RUST, "o")]:
        ax.scatter(time[mask], gap[mask], marker=symbol, s=32, alpha=.75,
                   facecolors=color, edgecolors="white", lw=.65, zorder=3)
    for row, name, xytext, symbol, color in [
        (1, "First call", (26, 11.8), "D", BLUE),
        (2, "Second call", (56, -16.8), "o", RUST),
    ]:
        ident = f"share_kvfp8_tp2_20261108_1831__{row}"
        x, y = time.at[ident], gap.at[ident]
        ax.scatter([x], [y], marker=symbol, s=68, facecolor=color, edgecolor="white", zorder=4)
        ax.annotate(f"{name}  {y:+.1f}".replace("-", "−"), (x, y), xytext=xytext,
                    va="center", color=color, weight="bold", size=10.5,
                    arrowprops={"arrowstyle": "-", "lw": 1.2, "color": color,
                                "shrinkB": 4.5, "shrinkA": 5}, zorder=5)
    save(fig, out, 1, "Time and energy shares before the first token")


def errors_by_turn(d, out):
    """Fig. 2. Error is estimated minus measured first-phase energy in joules."""
    means = d.groupby("turn")[["time_signed", "fixed_signed"]].mean()
    assert d.groupby("turn").size().eq(33).all() and len(means) == 9
    fig, ax = canvas()
    ax.axhline(0, color="#819AAD", lw=.9)
    for field, color, style, label in [
        ("time_signed", RUST, "o-", "Time split"), ("fixed_signed", BLUE, "D--", "Joint fit")
    ]:
        ax.plot(means.index, means[field], style, color=color, label=label, ms=6.5, lw=2)
    ax.set(xlim=(.7, 9.3), xticks=range(1, 10), ylim=(-550, 160),
           yticks=[-500, -300, -100, 100], xlabel="Call number within a sequence",
           ylabel="Signed error (J)")
    key(ax)
    save(fig, out, 2, "Mean signed error by position in 33 sequences")


def budget(m, out):
    """Fig. 3. Fraction of the share-error reduction achieved with all readings."""
    m = m.loc[m.subset.eq("all")].set_index(["study", "model"])
    models = ["no_parts", "budget_1", "budget_5", "joint", "budget_25", "budget_50", "all_parts"]
    ticks = np.arange(len(models))
    fig, ax = canvas(3.9, (.126, .195, .843, .633))
    ax.axvspan(2.77, 3.23, color="#E5F2FF", lw=0, zorder=-2)
    for study, n, label, color, style, offset in [
        ("calls", 297, "All 297 calls", BLUE, "o-", (-11, 15)),
        ("jobs", 378, "378 jobs", RUST, "s--", (12, -20)),
    ]:
        curve = m.loc[study].loc[models]
        assert curve.part_n.eq(n).all()
        errors = curve.part_pp.to_numpy()
        gain = 100 * (errors[0] - errors) / (errors[0] - errors[-1])
        ax.plot(ticks, gain, style, ms=6.5, lw=2, color=color, label=label, mew=1.4,
                mfc="white" if study == "jobs" else color)
        ax.annotate(f"{gain[3]:.1f}%", xy=(3, gain[3]), xytext=offset,
                    textcoords="offset points", color=color, weight="bold", ha="center",
                    va="center", bbox=dict(fc="white", ec="none", alpha=.96, pad=.7))
    ax.set_xticks(ticks, [0, 1, 5, 10, 25, 50, 100])
    ax.get_xticklabels()[3].set(color=BLUE, weight="bold")
    ax.set(xlim=(-.15, 6.15), ylim=(-6, 112), yticks=[0, 50, 100], ylabel="Gain (%)",
           xlabel="Phase reading budget (%)")
    key(ax)
    save(fig, out, 3, "Gain from trace selection at equally spaced budget levels")


def length_groups(d, out):
    """Fig. 4. Compute call-level MAPE separately at each starting length."""
    group = d.groupby("length")[["fixed", "cv"]].mean()
    assert group.shape == (6, 2)
    fig, ax = canvas(3.93, (.112, .196, .864, .64))
    ticks = np.arange(len(group))
    for field, shift, color, label in [
        ("fixed", -.193, BLUE, "Fixed fit"), ("cv", .193, TEAL, "Grouped validation")
    ]:
        bars = ax.bar(ticks + shift, group[field], width=.356, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=3.2, color=color, fontsize=10)
    ax.set_xticks(ticks, [f"{int(value):,}" for value in group.index])
    ax.set(xlim=(-.54, len(ticks)-.46), ylim=(0, 10), yticks=range(0, 11, 2),
           xlabel="Starting context length (tokens)", ylabel="Total MAPE (%)")
    key(ax)
    save(fig, out, 4, "Fixed fit and joint tuning by starting context length")


def transfer(rows, out):
    """Fig. 5. Ranges across calibration sets, not confidence intervals."""
    rows = rows.loc[(rows.direction == "1_to_2") & (rows.session == "November")]
    scores = rows.pivot(index="choice", columns="method", values="mape")
    methods = ["direct", "one_power_gain", "time_powers", "two_gains_frozen_share"]
    labels = ["Direct scaling", "One power factor", "Two local powers", "Two fitted factors"]
    assert scores[methods].shape == (3**5, 4) and scores[methods].notna().all().all()
    fig, ax = canvas(3.90, (.276, .203, .682, .745))
    ax.grid(False, axis="y")
    ax.grid(axis="x", color=GRID, lw=.9)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=10.6, pad=10)
    for i, (method, color) in enumerate(zip(methods, [RUST, "#607798", TEAL, BLUE])):
        sample = scores[method]
        lo, mid, hi = sample.min(), sample.median(), sample.max()
        ax.hlines(3-i, lo, hi, color=color, lw=2.6)
        ax.scatter([lo, hi], [3-i, 3-i], color=color, marker="|", s=105, lw=1.7)
        ax.scatter([mid], [3-i], color=color, s=75, edgecolor="white", lw=1.15, zorder=3)
        ax.text(mid, 3-i+.19, f"{mid:.2f}%", color=color, weight="bold", ha="center")
    ax.set_yticks(range(4), labels[::-1])
    ax.get_yticklabels()[0].set(color=BLUE, weight="bold")
    ax.set(xlim=(0, 25), ylim=(-.47, 3.58), xticks=range(0, 26, 5),
           xlabel="Total energy error (MAPE, %)")
    save(fig, out, 5, "One-to-two GPU transfer with five local readings")


def emissions(jobs, out):
    """Fig. 6. Emissions are estimates from metered GPU energy, not full-system measurements."""
    d = jobs.loc[jobs.setup.eq("Qwen3-8B_0shot")].set_index("language").copy()
    assert d.index.is_unique and len(d) == 122 and d.n_completed.eq(900).all()
    assert d.scenario_gCO2e_per_kWh.nunique() == 1
    d["millions"] = (d.input_tokens + d.output_tokens) / 1e6
    d["grams"] = d.joules * d.scenario_gCO2e_per_kWh / 3.6e6
    fig, ax = canvas(4.35, (.128, .183, .845, .769))
    ax.set(xscale="log", yscale="log", xlim=(.3, 6.8), ylim=(2.35, 800),
           xticks=[.35, .5, .75, 1, 1.5, 2, 3, 4, 6], yticks=[3, 10, 30, 100, 300, 600],
           xlabel="Input and output tokens (millions, log scale)",
           ylabel="Estimated GPU emissions (g CO₂e, log scale)")
    ax.minorticks_off()
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
    ax.grid(axis="x", color=GRID, lw=.9)
    others = d.drop(["hin_Latn", "hin_Deva"])
    ax.scatter(others.millions, others.grams, s=39, fc="#13828F", alpha=.7, ec="white", lw=.5)
    for lang, color, symbol, label, anchor in [
        ("hin_Latn", RUST, "D", "Hindi, Latin script", (.36, 169)),
        ("hin_Deva", BLUE, "o", "Hindi, Devanagari", (1.98, 8.3)),
    ]:
        point = d.loc[lang]
        xy = (point.millions, point.grams)
        ax.scatter(*xy, s=82, marker=symbol, fc=color, ec="white", lw=1.1, zorder=4)
        ax.annotate(f"{label}\n{point.millions:.2f}M tokens · {point.grams:.2f} g", xy,
                    xytext=anchor, color=color, weight="bold", va="center", size=10,
                    bbox=dict(boxstyle="round,pad=.25", fc="white", ec="none", alpha=.96),
                    arrowprops=dict(arrowstyle="-", lw=1.4, color=color, shrinkB=5, shrinkA=2))
    save(fig, out, 6, "Estimated GPU emissions from 122 zero-shot Qwen3-8B jobs")


def render(analysis, out):
    """Read the five result tables, check their coverage and draw all six graphs."""
    data = Path(analysis).resolve() / "results"
    out = Path(out).resolve()
    if out == Path(__file__).resolve().parent:
        raise ValueError("Choose another directory for --out to preserve the original PDFs.")
    inputs = ["Calls_966", "call_diagnostics", "metrics", "phase_transfer_combinations", "Jobs_500"]
    missing = [name + ".csv" for name in inputs if not (data / (name + ".csv")).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing under {data}: {', '.join(missing)}. Run the analysis first.")
    calls, diagnostics, metrics, transfer_scores, jobs = (read(data, name) for name in inputs)
    assert len(diagnostics) == 297 and diagnostics.sequence.nunique() == 33
    out.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(DRAW):
        time_and_energy(calls, out)
        errors_by_turn(diagnostics, out)
        budget(metrics, out)
        length_groups(diagnostics, out)
        transfer(transfer_scores, out)
        emissions(jobs, out)
    print(f"Saved six graphs as PDF, SVG and PNG in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True,
                        help="Analysis directory containing results/")
    parser.add_argument("--out", type=Path, required=True,
                        help="Directory to receive newly generated graphs")
    args = parser.parse_args()
    render(args.analysis, args.out)
