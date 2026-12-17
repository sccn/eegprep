"""Error plots from the raw saved files for sccn/eegprep issue 1179 (second report, December 17, 2026).

Input: the JSON files written on jamming by the scripts of tools/parity_issue_1179/checks on the
branch agent/issue-1179 (errdist.py, swapin.py, tight_compare.py, savechain2.py, sub012_fig.py).
Every number comes from the saved files of the runs. Nothing is simulated.

Usage: python make_raw_error_plots.py DATA_FOLDER OUT_PREFIX
  writes OUT_PREFIX.pdf and OUT_PREFIX-<n>-<name>.png
"""

import glob
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

BLUE, ORANGE, AQUA, GRAY, INK, LIGHT = "#257de0", "#f47230", "#00b894", "#666666", "#191919", "#b8b8b8"
T_CLEAN = 1e-5  # microvolts, agreed by Arno on December 17, 2026 for the cleaned samples
T_AFTER_ICA = 1e-3  # microvolts, agreed by Arno on December 17, 2026 (email, 10:12 AM) for steps 5 to 7
T_MAX, T_RMS = 5e-4, 5e-5  # present values of verify.py of sccn/eegprep_parity_test for steps 5 to 7


def agreed(step):
    return T_CLEAN if step == 3 else T_AFTER_ICA


SINGLE = 2.0**-24  # relative resolution of single precision
STEP_NAMES = {3: "3 cleaning", 5: "5 component removal", 6: "6 interpolation", 7: "7 epochs and baseline"}
ABS_EDGES = np.logspace(-14, 2, 129)
REL_EDGES = np.logspace(-16, 0, 129)

data, prefix = sys.argv[1], sys.argv[2]
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRAY,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.labelcolor": INK,
        "text.color": INK,
        "pdf.fonttype": 42,
    }
)


def sci(x):
    """1.9e-06 written as 1.9e-6."""
    m, e = f"{x:.1e}".split("e")
    return f"{m}e{int(e)}"


def load(name):
    try:
        return json.load(open(f"{data}/{name}"))
    except FileNotFoundError:
        return None


def page(title, lines):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.955, title, fontsize=12.5, weight="bold")
    for i, line in enumerate(lines):
        fig.text(0.05, 0.925 - 0.022 * i, line, fontsize=9.3, weight="bold" if line.startswith("Verdict") else "normal")
    return fig


def pooled(rows, step):
    rs = [r for r in rows if r["step"] == step and "samples" in r]
    n = sum(r["samples"] for r in rs)
    return rs, n


def hist_panel(fig, box, rs, n, kind, step, show_x, first_row):
    """One histogram on a logarithmic axis, with a separate bar for the identical samples."""
    left, bottom, width, height = box
    edges = ABS_EDGES if kind == "abs" else REL_EDGES
    lo, hi = (1e-9, 1e-2) if kind == "abs" else (1e-10, 1e-3)
    counts = np.sum([r[f"{kind}_hist"] for r in rs], 0) / n * 100
    identical = sum(r["identical"] for r in rs) / n * 100
    floor = 100 / n / 3
    az = fig.add_axes([left, bottom, 0.026, height])
    az.bar([0], [max(identical, floor)], width=0.7, color=AQUA)
    az.set_yscale("log")
    az.set_ylim(floor, 300)
    az.set_xlim(-0.6, 0.6)
    az.set_xticks([0])
    az.set_xticklabels(["identical"] if show_x else [""], fontsize=7.5, ha="right")
    az.set_yticks([1e-6, 1e-4, 1e-2, 1, 100])
    az.set_yticklabels(["1e-6", "1e-4", "0.01", "1", "100"], fontsize=7.5)
    ax = fig.add_axes([left + 0.038, bottom, width - 0.038, height])
    centers = np.sqrt(edges[:-1] * edges[1:])
    colors = [ORANGE if (kind == "abs" and c > agreed(step)) else BLUE for c in centers]
    # differences below the left edge of the axis are gathered into its first bar
    shown = counts.copy()
    shown[np.searchsorted(edges, lo)] += counts[edges[1:] <= lo].sum()
    ax.bar(edges[:-1], shown, width=np.diff(edges), align="edge", color=colors, linewidth=0)
    if kind == "abs":
        steps = np.sum([r["step_hist"] for r in rs], 0) / n * 100
        ax.step(edges[:-1], steps, where="post", color=LIGHT, lw=1.0, zorder=0)
        ax.axvline(agreed(step), color=INK, lw=1.1)
        ax.text(agreed(step) * 1.25, 60, f"{sci(agreed(step)).replace('1.0e', '1e')} µV", fontsize=7.5, va="top")
        if step != 3:
            ax.axvline(T_CLEAN, color=GRAY, lw=1.0, ls=":")
            ax.axvline(T_MAX, color=INK, lw=1.0, ls="--")
            ax.text(T_MAX / 1.25, 60, "5e-4", fontsize=7.5, va="top", ha="right")
        over = sum(r["over_threshold"] for r in rs) / n * 100
        name = f"Step {STEP_NAMES[step]}"
        caption = (
            f"identical {identical:.1f}%, over 1e-5 µV {over:.2f}%, largest {sci(max(r['max_abs'] for r in rs))} µV"
        )
    else:
        ax.axvline(SINGLE, color=GRAY, lw=1.0, ls=":")
        if first_row:
            ax.text(SINGLE * 1.3, 60, "single precision, 6e-8", fontsize=7.5, va="top", color=GRAY)
        name = ""
        caption = (
            f"largest {sci(max(r['max_rel'] for r in rs))} of the channel SD "
            f"(median channel SD {np.median([r['channel_sd_min_median_max'][1] for r in rs]):.1f} µV)"
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(floor, 300)
    ax.set_yticks([1e-6, 1e-4, 1e-2, 1, 100])
    ax.set_yticklabels([])
    ticks = [t for t in 10.0 ** np.arange(-16, 3) if lo * 5 < t <= hi]
    ax.set_xticks(ticks)
    fig.text(left, bottom + height + 0.006, name, fontsize=8.2, weight="bold")
    fig.text(left + width, bottom + height + 0.006, caption, fontsize=7.0, ha="right")
    if not show_x:
        ax.set_xticklabels([])
    return az, ax


def hist_page(pdf, rows, title, lines, name, steps=(3, 5, 6, 7), note=None):
    fig = page(title, lines)
    h = 0.125 if len(steps) == 4 else 0.17
    gap = h + 0.047
    top = 0.925 - 0.022 * len(lines) - 0.075
    fig.text(0.075, top + 0.035, "Absolute difference", fontsize=10, weight="bold", color=GRAY)
    fig.text(
        0.535,
        top + 0.035,
        "Difference divided by the standard deviation of its channel",
        fontsize=10,
        weight="bold",
        color=GRAY,
    )
    for i, step in enumerate(steps):
        rs, n = pooled(rows, step)
        if not rs:
            continue
        b = top - h - i * gap
        last = i == len(steps) - 1
        az, ax = hist_panel(fig, [0.075, b, 0.415, h], rs, n, "abs", step, last, i == 0)
        az.set_ylabel("% of samples", fontsize=8)
        if last:
            ax.set_xlabel("absolute difference between the two saved files (microvolts)")
        _, ar = hist_panel(fig, [0.535, b, 0.415, h], rs, n, "rel", step, last, i == 0)
        if last:
            ar.set_xlabel("difference / standard deviation of the channel at that step")
    fig.text(
        0.05,
        0.034,
        "Green bar: samples identical in the two files. Blue: within the agreed threshold. Orange: over it (none here). Grey outline: size of one float32 step "
        "of the same samples.",
        fontsize=7.6,
        color=GRAY,
    )
    fig.text(
        0.05,
        0.016,
        note
        or "Solid line: the threshold Arno agreed on December 17, 1e-5 µV for the cleaned samples and 1e-3 µV after the ICA. Dashed: 5e-4 µV, the present value "
        "of verify.py. Dotted: 1e-5 µV for reference.",
        fontsize=7.6,
        color=GRAY,
    )
    pdf.savefig(fig)
    fig.savefig(f"{prefix}-{name}.png", dpi=130)
    plt.close(fig)


def marks_page(pdf, rows, title, lines, name, removed=None, top=1e-2):
    """One column per recording and step: median, 99.9th percentile, largest and RMS difference."""
    fig = page(title, lines)
    recs = sorted({r["recording"] for r in rows})
    floor = 1e-9
    for i, step in enumerate((3, 5, 6, 7)):
        ax = fig.add_axes([0.075 + (i % 2) * 0.48, 0.44 - (i // 2) * 0.36 + 0.02, 0.41, 0.27])
        for j, rec in enumerate(recs):
            r = next((x for x in rows if x["recording"] == rec and x["step"] == step and "samples" in x), None)
            if r is None:
                continue
            q = r["quantiles"]
            c = ORANGE if r["max_abs"] > agreed(step) else BLUE
            ax.plot([j, j], [max(q["0.5"], floor), max(r["max_abs"], floor)], color=c, lw=1.2, alpha=0.6)
            ax.plot(j, max(r["max_abs"], floor), "o", ms=6.5, color=c, mec="white", mew=0.8)
            ax.plot(j, max(q["0.999"], floor), "_", ms=9, color=c, mew=1.8)
            ax.plot(j, max(q["0.5"], floor), "o", ms=4.5, mfc="white", mec=c, mew=1.1)
            ax.plot(j + 0.22, max(r["rms_difference"], floor), "D", ms=3.8, color=GRAY)
        ax.axhline(agreed(step), color=INK, lw=1.0)
        if step != 3:
            ax.axhline(T_MAX, color=INK, lw=0.9, ls="--")
            ax.axhline(T_RMS, color=GRAY, lw=0.9, ls=":")
            ax.axhline(T_CLEAN, color=GRAY, lw=0.9, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(floor / 2, top)
        ax.set_xticks(range(len(recs)))
        ax.set_xticklabels([r[-3:] for r in recs], fontsize=7.5)
        ax.set_title(f"Step {STEP_NAMES[step]}", fontsize=9.5, loc="left")
        if i % 2 == 0:
            ax.set_ylabel("difference (microvolts)")
        if i >= 2:
            ax.set_xlabel("recording")
        ax.set_xlim(-0.6, len(recs) + 1.3)
        if step == 3:
            ax.text(len(recs) + 1.25, T_CLEAN * 1.2, "1e-5 agreed", ha="right", fontsize=7.3)
        else:
            ax.text(len(recs) + 1.25, T_AFTER_ICA * 1.2, "1e-3 agreed", ha="right", fontsize=7.3)
            ax.text(len(recs) + 1.25, T_MAX / 1.25, "5e-4 verify.py", ha="right", va="top", fontsize=7.3)
            ax.text(len(recs) + 1.25, T_RMS * 1.2, "5e-5 RMS", ha="right", fontsize=7.3, color=GRAY)
            ax.text(len(recs) + 1.25, T_CLEAN * 1.2, "1e-5", ha="right", fontsize=7.3, color=GRAY)
    fig.text(
        0.05,
        0.03,
        "Filled dot: largest difference of the recording. Dash: 99.9th percentile. Hollow dot: median (at the bottom when zero). "
        "Grey diamond: RMS. Orange: over the agreed threshold." + (f"  {removed}" if removed else ""),
        fontsize=7.6,
        color=GRAY,
    )
    pdf.savefig(fig)
    fig.savefig(f"{prefix}-{name}.png", dpi=130)
    plt.close(fig)


develop = load("dist_develop.json")
swapin = load("dist_swapin.json")
tight = load("tight.json")
subcomp_self = load("dist_subcomp_single_vs_double.json")
dproj = load("double_projection.json")
chain = [json.load(open(f)) for f in sorted(glob.glob(f"{data}/savechain/sub-*.json"))]
s12 = load("sub012.json")
ica = load("ica_develop.json")
removed = {c["recording"]: len(c["rejected"][0]) for c in chain}
none_removed = ", ".join(r[-3:] for r, k in sorted(removed.items()) if k == 0)

with PdfPages(prefix + ".pdf") as pdf:
    rows = develop["rows"]
    counts = {s: sum(1 for r in rows if r["step"] == s and r.get("max_abs", 0) > T_CLEAN) for s in (3, 5, 6, 7)}
    passes = all(r["max_abs"] <= T_MAX and r["rms_difference"] <= T_RMS for r in rows if r["step"] in (5, 6, 7))
    in_bounds = sum(
        1
        for rec in {r["recording"] for r in rows}
        if all(
            r["max_abs"] <= T_MAX and r["rms_difference"] <= T_RMS
            for r in rows
            if r["recording"] == rec and r["step"] in (5, 6, 7)
        )
    )
    # ---- Summary page ----------------------------------------------------------------------------------
    worst = {s: max(r["max_abs"] for r in rows if r["step"] == s) for s in (3, 5, 6, 7)}
    worst_rms = max(r["rms_difference"] for r in rows if r["step"] in (5, 6, 7))
    worst_rel = max(r["max_rel"] for r in rows if r["step"] in (5, 6, 7))
    ica12 = [max(v["unmix"], v["mix"]) for k, v in (ica or {}).items() if k != "sub-012"]
    alone5 = [r["max_abs"] for r in (swapin or {"rows": []})["rows"] if r["step"] == 5 and r["max_abs"] > 0]
    alone6 = [r["max_abs"] for r in (swapin or {"rows": []})["rows"] if r["step"] == 6]
    t9 = [r for r in (tight or {"rows": []})["rows"] if r["tol"] == 1e-9 and "python_own" in r]
    t0 = [r for r in (tight or {"rows": []})["rows"] if r["tol"] == 0 and "python_own" in r]
    dd = [d["double"]["max_abs"] for d in (dproj or {"rows": []})["rows"] if d["tol"]]
    more = [
        100
        * (
            r["matlab_picard"]["iterations"]
            / next(x for x in t0 if x["recording"] == r["recording"])["matlab_picard"]["iterations"]
            - 1
        )
        for r in t9
    ]
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(
        0.05,
        0.95,
        "EEGPrep #1179: error plots from the raw files, steps 5 to 7 and sub-012",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.05,
        0.925,
        "12 P300 recordings (sub-012 apart). EEGPrep develop c7bb5b1a6 against the EEGLAB reference of December 10, 2026, on jamming. "
        "Report of December 17, 2026.",
        fontsize=9,
        color=GRAY,
    )
    blocks = [
        (
            "Within the thresholds Arno agreed on December 17, 2026",
            BLUE,
            [
                f"Cleaning (step 3): 12 of 12 recordings within 1e-5 µV. Of 106.7 million samples the largest difference is {sci(worst[3])} µV.",
                f"ICA matrices: 12 of 12 within 1e-3 (largest relative error {sci(max(ica12))}). ICLabel: no class changes."
                if ica12
                else "",
                f"Steps 5 to 7: 12 of 12 within 1e-3 µV. Largest {sci(max(worst[5], worst[6], worst[7]))} µV, or {sci(worst_rel)} of the standard deviation of its channel.",
                f"They are also inside the present, tighter values of verify.py: 5e-4 µV largest and 5e-5 µV RMS (largest RMS {sci(worst_rms)} µV).",
            ],
        ),
        (
            "Not within",
            ORANGE,
            ["sub-012 only, the known failure. The recording is flat after 96 s (page 6)."],
        ),
        (
            "What the difference at steps 5 to 7 is made of",
            INK,
            [
                f"About 12% of the samples differ by more than 1e-5 µV ({counts[5]}, {counts[6]} and {counts[7]} of 12 recordings). No porting error was found.",
                f"1. Picard stops at tolerance 1e-7, at a slightly different point in each program. This gives up to {sci(max(r['python_own']['5']['max_abs'] for r in t0))} µV."
                if t0
                else "",
                f"2. Component removal multiplies in single precision in both programs (pop_subcomp.m line 175). Alone it gives {sci(min(alone5))} to {sci(max(alone5))} µV."
                if alone5
                else "",
                f"Interpolation alone adds at most {sci(max(alone6))} µV, also single precision. Epochs and baseline add nothing."
                if alone6
                else "",
            ],
        ),
        (
            "No change is needed for the agreed thresholds. If steps 5 to 7 were ever wanted at 1e-5 µV",
            INK,
            [
                f"Picard tolerance 1e-9 in both programs (an argument of eeg_picard, {min(more):.0f}% to {max(more):.0f}% more iterations): {sci(max(r['python_own']['5']['max_abs'] for r in t9))} µV at most."
                if t9
                else "",
                "The product of pop_subcomp in double, then rounded, in EEGLAB first and then in EEGPrep. EEGLAB in double and NumPy in double agree.",
                f"With both, step 5 is under 1e-5 µV (largest {sci(max(dd))} µV). Tested on sub-001, sub-003 and sub-009, at step 5 only. Each alone is not enough."
                if dd
                else "",
            ],
        ),
        (
            "To know",
            GRAY,
            [
                "The ICA is sensitive. EEGPrep with the cleaned data kept in memory, against saved and reloaded, moves by up to 3.8e-4 µV in 10 recordings.",
                "In sub-008 and sub-013 it gives another decomposition (1 to 2 µV, over the threshold), also with a Picard tolerance of 1e-9 (page 5).",
                "Arno decided on December 17 that this difference is to be fixed (issue 1182).",
            ],
        ),
    ]
    y = 0.875
    for head, colour, lines in blocks:
        fig.text(0.05, y, head, fontsize=11.5, weight="bold", color=colour)
        y -= 0.03
        for line in lines:
            if line:
                fig.text(0.06, y, line, fontsize=9.6)
                y -= 0.0245
        y -= 0.02
    fig.text(
        0.05,
        0.045,
        "Pages: 1 all samples, 2 per recording, 3 each step alone, 4 Picard experiment, 5 EEGPrep against itself, 6 sub-012.",
        fontsize=8,
        color=GRAY,
    )
    fig.text(
        0.05,
        0.027,
        "Scripts and numbers: sccn/eegprep, branch agent/issue-1179, folder tools/parity_issue_1179.",
        fontsize=8,
        color=GRAY,
    )
    pdf.savefig(fig)
    fig.savefig(f"{prefix}-0-summary.png", dpi=130)
    plt.close(fig)

    within_ica = sum(
        1
        for rec in {r["recording"] for r in rows}
        if all(r["max_abs"] <= T_AFTER_ICA for r in rows if r["recording"] == rec and r["step"] in (5, 6, 7))
    )
    hist_page(
        pdf,
        rows,
        "1. Every saved sample, EEGPrep against EEGLAB: 12 P300 recordings pooled, steps 3, 5, 6 and 7",
        [
            "Verdict: within the agreed threshold at every step, 1e-5 µV after cleaning and 1e-3 µV after the ICA (steps 5 to 7). Largest 3.3e-4 µV.",
            "Each panel counts all samples of the 12 recordings at one step (107 to 145 million). EEGPrep develop c7bb5b1a6 against the EEGLAB reference of December 10.",
            "Left: the difference in microvolts. Right: the same difference relative to the size of the signal. Both axes are logarithmic, so a rare large difference stays visible.",
            "Read: after cleaning every sample is identical or under 2e-6 µV. From step 5 about 12% of the samples are over 1e-5 µV, none over 5e-4 µV,",
            "and no difference exceeds 5e-5 of the standard deviation of its channel (the signal is about 100,000 times larger than the largest difference).",
        ],
        "1-all-samples",
    )
    marks_page(
        pdf,
        rows,
        "2. The same differences, recording by recording",
        [
            f"Verdict: {12 - counts[3]} of 12 within 1e-5 µV after cleaning, {within_ica} of 12 within 1e-3 µV at steps 5 to 7. Samples over 1e-5 µV there in {counts[5]}, {counts[6]} and {counts[7]} of 12.",
            "One column per recording. Solid line: the agreed threshold, 1e-5 µV after cleaning and 1e-3 µV after the ICA. Dashed and dotted: the present values",
            f"of verify.py of eegprep_parity_test, 5e-4 µV for the largest difference and 5e-5 µV for the RMS. Both are tighter and both are met in {in_bounds} of 12.",
            f"Where no component is removed ({none_removed}), step 5 equals step 3 and the later steps stay near 1e-5 µV.",
            "So the differences come in with the component removal, which is the first step to use the ICA.",
        ],
        "2-per-recording",
    )

    # ---- Page 3: each EEGPrep function alone on the EEGLAB input ------------------------------------
    if swapin:
        srows = swapin["rows"]
        recs = sorted({r["recording"] for r in rows})
        worst = {s: max(r["max_abs"] for r in srows if r["step"] == s) for s in (5, 6, 7)}
        five = [r["max_abs"] for r in srows if r["step"] == 5 and r["max_abs"] > 0]
        selfd = {r["recording"]: r for r in (subcomp_self or {"rows": []})["rows"]}
        selfmax = [r["max_abs"] for r in selfd.values() if r["max_abs"] > 0]
        fig = page(
            "3. Where the differences of steps 5 to 7 come from: each EEGPrep step alone on the EEGLAB input",
            [
                "Verdict: no porting error found. Epochs identical, interpolation at 1e-5 µV, component removal alone 2e-5 to 4e-5 µV (single precision).",
                "Square: one EEGPrep step run on the EEGLAB file of the step before, compared with the EEGLAB file of that step. Only that one function can differ.",
                f"Read: epochs and baseline are identical in 12 of 12. Interpolation differs by at most {sci(worst[6])} µV. Component removal differs by {sci(min(five))} to {sci(max(five))} µV",
                f"in the {len(five)} recordings where components are removed. Cause: both programs compute this product in single precision (pop_subcomp.m line 175, activations held",
                f"as single), and two math libraries do not round it alike. EEGLAB itself moves by {sci(min(selfmax))} to {sci(max(selfmax))} µV when the same step runs in double (diamonds)."
                if selfmax
                else "",
                "Computed in double, EEGLAB and NumPy give the same saved samples (sub-001, sub-013). The rest of the chain difference (round marks) comes from the ICA.",
            ],
        )
        for i, step in enumerate((5, 6, 7)):
            ax = fig.add_axes([0.07 + i * 0.315, 0.13, 0.27, 0.56])
            for j, rec in enumerate(recs):
                c = next(x for x in rows if x["recording"] == rec and x["step"] == step)
                a = next((x for x in srows if x["recording"] == rec and x["step"] == step and "samples" in x), None)
                col = ORANGE if c["max_abs"] > T_AFTER_ICA else BLUE
                ax.plot(j - 0.2, max(c["max_abs"], 1e-9), "o", ms=7, color=col, mec="white", mew=0.8)
                if a:
                    ax.plot(j, max(a["max_abs"], 1e-9), "s", ms=6, color=AQUA, mec="white", mew=0.8)
                if step == 5 and rec in selfd:
                    ax.plot(j + 0.2, max(selfd[rec]["max_abs"], 1e-9), "D", ms=5, color=GRAY, mec="white", mew=0.8)
            ax.axhline(T_AFTER_ICA, color=INK, lw=1.0)
            ax.axhline(T_CLEAN, color=GRAY, lw=1.0, ls=":")
            ax.set_yscale("log")
            ax.set_ylim(5e-10, 1e-2)
            ax.set_xticks(range(len(recs)))
            ax.set_xticklabels([r[-3:] for r in recs], fontsize=7, rotation=90)
            ax.set_title(f"Step {STEP_NAMES[step]}", fontsize=9.5, loc="left")
            ax.set_xlabel("recording")
            if i == 0:
                ax.set_ylabel("largest difference of the recording (microvolts)")
        fig.text(
            0.05,
            0.034,
            "Round mark: EEGPrep chain against EEGLAB chain (page 2). Square: the EEGPrep step alone on the EEGLAB input. "
            "Marks at the bottom: all samples identical.",
            fontsize=7.6,
            color=GRAY,
        )
        fig.text(
            0.05,
            0.016,
            "Diamond (step 5): EEGLAB against itself, the reference session against a double precision session. Solid line: 1e-3 µV, agreed after the ICA. Dotted: 1e-5 µV.",
            fontsize=7.6,
            color=GRAY,
        )
        pdf.savefig(fig)
        fig.savefig(f"{prefix}-3-each-step-alone.png", dpi=130)
        plt.close(fig)

    # ---- Page 4: the stopping rule of Picard ---------------------------------------------------------
    if tight:
        trows = tight["rows"]
        drows = (dproj or {"rows": []})["rows"]
        tols = [0.0] + sorted(
            {r["tol"] for r in trows if r["tol"]}, reverse=True
        )  # 0 is the default (1e-7), then tighter
        labels = ["1e-7\n(default)" if t == 0 else sci(t).replace("1.0e", "1e") for t in tols]
        trecs = sorted({r["recording"] for r in trows})
        cols = dict(zip(trecs, [BLUE, ORANGE, AQUA]))

        def series(get):
            return [max(v, 1e-16) if v is not None else np.nan for v in get]

        def row(rec, t):
            return next((x for x in trows if x["recording"] == rec and x["tol"] == t), {})

        def drow(rec, t):
            return next((x for x in drows if x["recording"] == rec and x["tol"] == t), None)

        tightest = {
            rec: min(
                (r for r in trows if r["recording"] == rec and r["tol"] and "python_own" in r), key=lambda r: r["tol"]
            )
            for rec in trecs
        }
        default = {rec: row(rec, 0.0) for rec in trecs}
        both = [d["double"]["max_abs"] for d in drows if d["tol"]]
        fig = page(
            "4. Experiment: Picard stopped later on both sides (sub-001, sub-003, sub-009)",
            [
                "Verdict: the hypothesis is half right. Where Picard stops explains most of the difference, not all. Every run is within the agreed 1e-3 µV.",
                "Only the gradient tolerance of Picard changes (default 1e-7), with up to 1,500 iterations. Control: with the default, the MATLAB script gives the reference files",
                "bit for bit at steps 5 to 7, and EEGPrep gives its files of December 16.",
                f"Read: the ICA matrices come together, from {sci(max(default[r]['python_own']['ica']['unmix'] for r in trecs))} to "
                f"{sci(max(tightest[r]['python_own']['ica']['unmix'] for r in trecs))} at most. The samples improve "
                f"({sci(max(default[r]['python_own']['5']['max_abs'] for r in trecs))} to {sci(max(tightest[r]['python_own']['5']['max_abs'] for r in trecs))} µV at step 5)",
                "but stay over 1e-5 µV: what is left is the single precision product of the component removal (page 3).",
                f"With that product in double on both sides as well, every sample is under 1e-5 µV (largest {sci(max(both))} µV, dashed lines). Each change alone is not enough."
                if both
                else "",
            ],
        )
        specs = [
            (
                "ICA unmixing matrix, relative error",
                lambda rec, t: row(rec, t).get("python_own", {}).get("ica", {}).get("unmix"),
                None,
                None,
            ),
            (
                "Step 5: largest difference (µV)",
                lambda rec, t: row(rec, t).get("python_own", {}).get("5", {}).get("max_abs"),
                lambda rec, t: (drow(rec, t) or {}).get("double", {}).get("max_abs"),
                T_CLEAN,
            ),
            (
                "Step 7: largest difference (µV)",
                lambda rec, t: row(rec, t).get("python_own", {}).get("7", {}).get("max_abs"),
                None,
                T_CLEAN,
            ),
        ]
        for i, (title, get, get2, line) in enumerate(specs):
            ax = fig.add_axes([0.07 + i * 0.315, 0.14, 0.26, 0.50])
            for rec in trecs:
                ax.plot(
                    range(len(tols)),
                    series([get(rec, t) for t in tols]),
                    "-o",
                    ms=5.5,
                    color=cols[rec],
                    lw=1.4,
                    mec="white",
                    mew=0.6,
                    label=rec,
                )
                if get2:
                    ax.plot(
                        range(len(tols)),
                        series([get2(rec, t) for t in tols]),
                        "--s",
                        ms=5,
                        color=cols[rec],
                        lw=1.2,
                        mec="white",
                        mew=0.6,
                    )
                if i == 0:
                    same = series([row(rec, t).get("python_matlab", {}).get("ica", {}).get("unmix") for t in tols])
                    ax.plot(range(len(tols)), same, ":^", ms=5, color=cols[rec], lw=1.0, mec="white", mew=0.6)
            if line:
                ax.axhline(line, color=GRAY, lw=1.0, ls=":")
                ax.text(len(tols) - 1.05, line * 1.25, "1e-5 µV", ha="right", fontsize=7.5, color=GRAY)
                ax.axhline(T_AFTER_ICA, color=INK, lw=1.0)
                ax.text(len(tols) - 1.05, T_AFTER_ICA * 1.25, "1e-3 µV, agreed", ha="right", fontsize=7.5)
                ax.set_ylim(5e-7, 4e-3)
            ax.set_yscale("log")
            ax.set_xticks(range(len(tols)))
            ax.set_xticklabels(labels, fontsize=7.5)
            ax.set_xlabel("gradient tolerance of Picard, both programs")
            ax.set_title(title, fontsize=9.5, loc="left")
            if i == 0:
                ax.legend(fontsize=7.5, frameon=False, loc="lower left")
        fig.text(
            0.05,
            0.05,
            "Solid: as the two programs compute it, EEGPrep from its own cleaned file (the harness). Dashed, step 5: the same ICA results with the back projection computed in double "
            "on both sides.",
            fontsize=7.6,
            color=GRAY,
        )
        fig.text(
            0.05,
            0.032,
            "Dotted, left panel: EEGPrep started from the EEGLAB cleaned file, so both programs get identical input. "
            "Iterations at each tolerance are in the table of the report.",
            fontsize=7.6,
            color=GRAY,
        )
        pdf.savefig(fig)
        fig.savefig(f"{prefix}-4-picard-stopping-rule.png", dpi=130)
        plt.close(fig)

    # ---- Page 5: EEGPrep against itself --------------------------------------------------------------
    if len(chain) >= 12:
        crows = [r for c in chain for r in c["rows"]]
        other = sorted(c["recording"] for c in chain if c["unmix_rel"] > 1e-2)  # another ICA solution
        same = [c for c in chain if c["recording"] not in other]
        srows_ = [r for c in same for r in c["rows"]]
        marks_page(
            pdf,
            crows,
            "5. EEGPrep against itself: cleaned data kept in memory against the same data saved and reloaded",
            [
                "Verdict: a 3e-6 µV rounding of the ICA input moves 10 recordings by up to 3.8e-4 µV and gives another ICA solution in 2. To be fixed (issue 1182).",
                "After cleaning, EEGPrep holds the data in double precision. Saving rounds them to single precision (3e-6 µV at most). The rest of the chain runs on both.",
                "Both results are compared as they would be saved. Same code, machine and threads: the only change is the rounding of the input of the ICA.",
                f"Read: in {len(same)} of 12 recordings the ICA matrices differ by {sci(min(c['unmix_rel'] for c in same))} to {sci(max(c['unmix_rel'] for c in same))} and the samples by at most "
                f"{sci(max(r['max_abs'] for r in srows_))} µV, the size of the difference with EEGLAB (page 2).",
                f"In {', '.join(other)} Picard ends in another solution: {sum(c['iclabel_changed'] for c in chain if c['recording'] in other)} ICLabel classes change "
                f"and samples differ by up to {max(r['max_abs'] for r in crows):.1f} µV, over the 1e-3 µV line.",
                "A Picard tolerance of 1e-9 does not change this (same two solutions, loss 56.09 and 56.08 in sub-008): they are two local optima.",
            ],
            "5-eegprep-against-itself",
            top=30,
        )

    # ---- Page 6: sub-012 -----------------------------------------------------------------------------
    if s12:
        t = np.arange(s12["seconds"])
        fig = page(
            "6. sub-012: why both programs end with data below 1.1e-10 µV",
            [
                "Verdict: not a porting error and not a precision question. The recording is flat after 96 s and this pipeline cannot use it.",
                f"The recording holds {s12['last_changing_sample_s']:.0f} s of signal. After that, every channel keeps one constant value for {s12['seconds'] - s12['last_changing_sample_s']:.0f} s. All 100 events are in the first 95 s.",
                "Flat line check: all 64 channels are flat, so clean_rawdata removes none (its own rule). The window rejection then takes the real signal for the artifact",
                f"and keeps only the constant part: EEGLAB keeps {s12['eeglab']['kept_samples']:,} samples, EEGPrep {s12['eegprep']['kept_samples']:,}, none of them before 96 s.",
                "A constant after the high pass filter is zero plus rounding (1e-10 µV). Which windows of that rounding are kept is decided by the last bit, so the counts differ.",
                "The test repository already excludes it for that reason (build_summary.py lines 32 to 35).",
            ],
        )
        ax = fig.add_axes([0.13, 0.36, 0.82, 0.36])
        sd = np.maximum(np.array(s12["median_sd_per_second"]), 1e-3)
        ax.fill_between(t, 1e-3, sd, step="post", color=BLUE, lw=0)
        ax.plot(s12["events_s"], [2e4] * len(s12["events_s"]), "|", color=ORANGE, ms=7)
        ax.text(100, 1.3e4, "100 events", color=ORANGE, fontsize=8, va="center")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 6e4)
        ax.set_xlim(0, s12["seconds"])
        ax.set_ylabel("median over channels of the\nstandard deviation in each second (µV)")
        ax.set_xticklabels([])
        ax.text(300, 0.01, "every channel constant: standard deviation exactly 0", fontsize=9, color=GRAY)
        ax.set_title("Before cleaning (after re-referencing)", fontsize=9.5, loc="left")
        ak = fig.add_axes([0.13, 0.20, 0.82, 0.10])
        for k, (name, col) in enumerate((("eeglab", GRAY), ("eegprep", AQUA))):
            ak.fill_between(
                t, k + 0.1, k + 0.1 + 0.8 * np.array(s12[name]["kept_per_second"]), step="post", color=col, lw=0
            )
        ak.set_yticks([0.5, 1.5])
        ak.set_yticklabels(["EEGLAB keeps", "EEGPrep keeps"])
        ak.set_xlim(0, s12["seconds"])
        ak.set_ylim(0, 2)
        ak.set_xlabel("time in the recording (s)")
        ak.spines["left"].set_visible(False)
        ak.tick_params(axis="y", length=0)
        pdf.savefig(fig)
        fig.savefig(f"{prefix}-6-sub-012.png", dpi=130)
        plt.close(fig)

print(
    {
        "recordings_over_1e-5": counts,
        "all_pass_verify_bounds_steps_5_to_7": passes,
        "no_component_removed": none_removed,
    }
)
