"""Markdown tables of the second error report of issue 1179 (December 17, 2026), from the same JSON files as the figures.

Usage: python make_tables.py DATA_FOLDER > tables.md
"""

import glob
import json
import sys

data = sys.argv[1]
T = 1e-5


def sci(x):
    if x == 0:
        return "0"
    m, e = f"{x:.1e}".split("e")
    return f"{m}e{int(e)}"


def load(name):
    return json.load(open(f"{data}/{name}"))


def pct(a, b):
    return f"{100 * a / b:.2f}%"


dev = load("dist_develop.json")["rows"]
swap = load("dist_swapin.json")["rows"]
selfd = {r["recording"]: r for r in load("dist_subcomp_single_vs_double.json")["rows"]}
tight = load("tight.json")["rows"]
dproj = load("double_projection.json")["rows"]
chain = [json.load(open(f)) for f in sorted(glob.glob(f"{data}/savechain/sub-*.json"))]
recs = sorted({r["recording"] for r in dev})

print("### Table 1. EEGPrep against EEGLAB, every saved sample, per recording and step (µV)\n")
print("| Rec. | Step | Identical | Over 1e-5 | Median | 99.9th pct | Largest | RMS | Largest / SD |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for rec in recs:
    for step in (3, 5, 6, 7):
        r = next(x for x in dev if x["recording"] == rec and x["step"] == step)
        print(
            f"| {rec[-3:]} | {step} | {pct(r['identical'], r['samples'])} | {pct(r['over_threshold'], r['samples'])} | {sci(r['quantiles']['0.5'])} | "
            f"{sci(r['quantiles']['0.999'])} | {sci(r['max_abs'])} | {sci(r['rms_difference'])} | {sci(r['max_rel'])} |"
        )
print("\nSD is the standard deviation of the channel at that step. Samples per recording: 4.9 to 15.3 million.")

print("\n### Table 2. Pooled over the 12 recordings (µV)\n")
print("| Step | Samples | Identical | Over 1e-5 | Recordings over 5e-4 | Largest | Largest RMS | Largest / SD |")
print("|---:|---:|---:|---:|---:|---:|---:|---:|")
for step in (3, 5, 6, 7):
    rs = [x for x in dev if x["step"] == step]
    n = sum(r["samples"] for r in rs)
    print(
        f"| {step} | {n:,} | {pct(sum(r['identical'] for r in rs), n)} | {pct(sum(r['over_threshold'] for r in rs), n)} | {sum(1 for r in rs if r['max_abs'] > 5e-4)} | "
        f"{sci(max(r['max_abs'] for r in rs))} | {sci(max(r['rms_difference'] for r in rs))} | {sci(max(r['max_rel'] for r in rs))} |"
    )

print("\n### Table 3. Largest difference (µV) of the chain and of each EEGPrep step alone on the EEGLAB input\n")
print("| Rec. | Removed | 5 chain | 5 alone | 5 EEGLAB single vs double | 6 chain | 6 alone | 7 chain | 7 alone |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
removed = {c["recording"]: c["rejected"][1] for c in chain}
for rec in recs:
    g = lambda rows, step: sci(next(x for x in rows if x["recording"] == rec and x["step"] == step)["max_abs"])  # noqa: E731
    print(
        f"| {rec[-3:]} | {', '.join(map(str, removed[rec])) or 'none'} | {g(dev, 5)} | {g(swap, 5)} | {sci(selfd[rec]['max_abs'])} | {g(dev, 6)} | {g(swap, 6)} | "
        f"{g(dev, 7)} | {g(swap, 7)} |"
    )
print(
    "\nRemoved: the components removed at step 5. 5 EEGLAB single vs double: the EEGLAB reference session against EEGLAB in a double precision session."
)


def tol_label(t):
    return "1e-7 (default)" if t == 0 else sci(t).replace("1.0e", "1e")


own = [r for r in tight if r.get("python_own")]
print("\n### Table 4. Picard stopped later on both sides: the ICA\n")
print(
    "| Rec. | Tolerance | Iterations EEGLAB | Iterations EEGPrep | ICA unmixing error | ICA mixing error | ICLabel changed |"
)
print("|---|---:|---:|---:|---:|---:|---:|")
for r in own:
    p = r["python_own"]
    print(
        f"| {r['recording'][-3:]} | {tol_label(r['tol'])} | {r['matlab_picard']['iterations']} | {p['picard']['iterations']} | {sci(p['ica']['unmix'])} | {sci(p['ica']['mix'])} | "
        f"{p['iclabel_changed']} of {p['components']} |"
    )

print("\n### Table 5. Picard stopped later on both sides: the samples (µV)\n")
print("| Rec. | Tolerance | 5 largest | 5 over 1e-5 | 5 largest, product in double | 6 largest | 7 largest | 7 RMS |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
for r in own:
    p = r["python_own"]
    d = next((x for x in dproj if x["recording"] == r["recording"] and x["tol"] == r["tol"]), None)
    print(
        f"| {r['recording'][-3:]} | {tol_label(r['tol'])} | {sci(p['5']['max_abs'])} | {pct(p['5']['over_threshold'], p['5']['samples'])} | "
        f"{sci(d['double']['max_abs']) if d else 'n/a'} | {sci(p['6']['max_abs'])} | {sci(p['7']['max_abs'])} | {sci(p['7']['rms_difference'])} |"
    )
same = [r for r in tight if r.get("python_matlab")]
if same:
    print("\n### Table 6. Same experiment with EEGPrep started from the EEGLAB cleaned file (identical input)\n")
    print(
        "| Rec. | Tolerance | Iterations EEGLAB | Iterations EEGPrep | ICA unmixing error | 5 largest (µV) | 7 largest (µV) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in same:
        p = r["python_matlab"]
        print(
            f"| {r['recording'][-3:]} | {tol_label(r['tol'])} | {r['matlab_picard']['iterations']} | {p['picard']['iterations']} | {sci(p['ica']['unmix'])} | "
            f"{sci(p['5']['max_abs'])} | {sci(p['7']['max_abs'])} |"
        )

print("\n### Table 7. EEGPrep against itself: cleaned data kept in memory against saved and reloaded (µV)\n")
print("| Rec. | ICA unmixing | ICLabel changed | Removed | 5 largest | 5 over 1e-5 | 6 largest | 7 largest | 7 RMS |")
print("|---|---:|---:|---|---:|---:|---:|---:|---:|")
for c in chain:
    s = {r["step"]: r for r in c["rows"]}
    print(
        f"| {c['recording'][-3:]} | {sci(c['unmix_rel'])} | {c['iclabel_changed']} of {c['components']} | {', '.join(map(str, c['rejected'][1])) or 'none'} | "
        f"{sci(s[5]['max_abs'])} | {pct(s[5]['over_threshold'], s[5]['samples'])} | {sci(s[6]['max_abs'])} | {sci(s[7]['max_abs'])} | {sci(s[7]['rms_difference'])} |"
    )
print(
    "\nThe same components are removed in both copies. ICA unmixing: relative difference of the stored matrices, without matching the components."
)
