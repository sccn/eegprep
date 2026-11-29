"""Question 3 of sccn/eegprep pull request 868: where do the data of the ds003343 BDF
files start? Read the same file from the header-length field (4608, what EEGLAB/BIOSIG
does) and from 256*(ns+1) (5376, the EDF/BDF layout), compare continuity and triggers,
and plot both. Usage: q3.py <file.bdf> <events.tsv> <out.png>
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

path, events_tsv, out_png = sys.argv[1:4]
raw = np.fromfile(path, dtype=np.uint8)
h = raw[:256].tobytes()
ns = int(h[252:256])
field = int(h[184:192])
true_len = 256 * (ns + 1)
sig = raw[256:true_len].tobytes()


def col(start, width):
    return [sig[start * ns + i * width: start * ns + (i + 1) * width].decode("latin1").strip() for i in range(ns)]


labels = col(0, 16)
pmin = np.array(col(104, 8), float)
pmax = np.array(col(112, 8), float)
dmin = np.array(col(120, 8), float)
dmax = np.array(col(128, 8), float)
spr = int(col(216, 8)[0])
fs = spr  # record duration is 1 s
gain = (pmax - pmin) / (dmax - dmin)
offset = pmin - gain * dmin
rec_bytes = ns * spr * 3


def read(start):
    nrec = (raw.size - start) // rec_bytes
    b = raw[start:start + nrec * rec_bytes].reshape(-1, 3).astype(np.int32)
    v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    v = np.where(v >= 1 << 23, v - (1 << 24), v)
    v = v.reshape(nrec, ns, spr).transpose(1, 0, 2).reshape(ns, nrec * spr)
    return v, nrec


readings = {f"from byte {field} (header-length field, EEGLAB)": read(field),
            f"from byte {true_len} (256 x (channels + 1), new reader)": read(true_len)}
eeg = [i for i, l in enumerate(labels) if not l.upper().startswith(("TRIG", "STATUS"))]
print(f"{path.split('/')[-1]}: {ns} channels, {fs} Hz, header field {field}, 256*(ns+1) {true_len}")
for name, (v, nrec) in readings.items():
    x = v[eeg] * gain[eeg, None] + offset[eeg, None]
    d = np.abs(np.diff(x, axis=1))
    pos = np.arange(d.shape[1]) % spr  # d[:, k] is the step from sample k to k+1
    ordinary = np.median(d[:, (pos != spr - 1) & (pos != 255)])
    at_rec = np.median(d[:, pos == spr - 1])
    at_256 = np.median(d[:, pos == 255])
    at_244 = np.median(d[:, pos == 243])
    print(f"\n{name}: {nrec} complete records")
    print(f"  median |step| between neighbouring samples: {ordinary:.2f} uV")
    print(f"  median |step| across a record boundary:     {at_rec:.2f} uV ({at_rec / ordinary:.1f} x)")
    print(f"  median |step| at sample 256 of a record:    {at_256:.2f} uV ({at_256 / ordinary:.1f} x)")
    print(f"  median |step| at sample 244 of a record:    {at_244:.2f} uV ({at_244 / ordinary:.1f} x)")
    print(f"  first 3 values of {labels[eeg[0]]}: {x[0, :3]}")
    st = v[labels.index("STATUS")] & 0xFF
    on = np.flatnonzero(np.diff(st) != 0) + 1
    on = on[st[on] != 0]
    print(f"  STATUS low byte: {on.size} onsets, first {list(zip(on[:6].tolist(), st[on[:6]].tolist()))}")
    readings[name] = (x, nrec, on, st)

ev = np.genfromtxt(events_tsv, delimiter="\t", names=True, dtype=None, encoding="utf8")
print(f"\nevents.tsv: {ev.size} events, first {list(zip(ev['onset'][:6].tolist(), ev['event_value'][:6].tolist()))}")
for name, (x, nrec, on, st) in readings.items():
    for unit, scale in (("samples", 1.0), ("ms", fs / 1000.0), ("s", float(fs))):
        lat = np.round(np.asarray(ev["onset"], float) * scale).astype(int)
        for shift in (0, 1):
            ok = [(0 <= l - shift < st.size) and st[l - shift] == val and st[l - shift - 1] != val
                  for l, val in zip(lat, ev["event_value"])]
            if sum(ok) > ev.size // 2:
                print(f"  {name}: {sum(ok)} of {ev.size} events.tsv onsets ({unit}, {shift}-based shift) "
                      f"fall on a STATUS onset of the same value")

fig, axes = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True)
t0, dur = int(sys.argv[4]) if len(sys.argv) > 4 else 100, 3  # seconds
show = eeg[:8]
for ax, (name, (x, nrec, on, st)) in zip(axes, readings.items()):
    seg = x[:, t0 * fs:(t0 + dur) * fs]
    t = t0 + np.arange(seg.shape[1]) / fs
    step = 150.0
    for k, ch in enumerate(show):
        y = seg[k] - np.median(seg[k])
        ax.plot(t, np.clip(y, -step, step) - k * step, lw=0.6, color="#1f4e79")
    k = len(show)
    trig = st[t0 * fs:(t0 + dur) * fs].astype(float)
    ax.plot(t, trig / 255.0 * step - k * step - step / 2, lw=0.6, color="#b03a2e")
    for b in range(t0, t0 + dur + 1):
        ax.axvline(b, color="0.6", lw=0.5, ls=":")
    ax.set_yticks([-k * step for k in range(len(show))] + [-len(show) * step])
    ax.set_yticklabels([labels[c] for c in show] + ["STATUS\n(triggers)"])
    ax.set_title(f"Data read {name}", fontsize=10, loc="left")
    ax.set_ylabel("channels, 150 uV apart (clipped)")
axes[1].set_xlabel("time (s); dotted lines are the borders of the 1 s data records")
fig.suptitle(path.split("/")[-1], fontsize=10)
fig.tight_layout()
fig.savefig(out_png, dpi=130)
print("\nsaved", out_png)
