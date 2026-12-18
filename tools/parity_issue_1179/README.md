# Parity measurement of issue 1179

This folder reruns the measurement reported on
[issue 1179](https://github.com/sccn/eegprep/issues/1179): why the high-pass
filter of `clean_drifts` differs from MATLAB, and what an FFTW path and float32
rounding change on the 13 P300 recordings. It belongs to a proposal that is not
merged.

## One command

On jamming, from a checkout of this branch:

```bash
R=/mnt/v1/arno/parity_ica
$R/venv/bin/python tools/parity_issue_1179/rerun.py \
    --work $R/fix1179/rerun \
    --harness $R/clean53-before.xucvKTHx/run \
    --reference $R/clean53-before.xucvKTHx/run \
    --pyfftw-path $R/fix1179/pyfftw_path
```

Add `--recordings sub-002` for one recording (about 2 minutes). The 13
recordings take about 55 minutes. The script was tested on sub-002: all 28
saved step files equal those of the December 16 run bit for bit. The script builds one source tree for each
variant from the commits below, runs the seven pipeline steps, compares every
saved step with the saved MATLAB output, and writes `versions.json`, `runs.log`
and `tables.md` in the work folder. `--blas-threads 1` repeats the thread
setting of the December 10 run.

## Variants

| Variant | EEGPrep source | Extra |
|---|---|---|
| `develop` | `c7bb5b1a6` (develop of December 16, 2026) | |
| `fftw` | `5c5ec4d9e` (this branch) | `pyfftw` on the path |
| `single` | `c7bb5b1a6` | `float32_rounding.patch` |
| `both` | `5c5ec4d9e` | `pyfftw` and the patch |
| `single_full` | `c7bb5b1a6` | `float32_rounding_full.patch` |

`float32_rounding.patch` rounds `data` and `icaact` to float32 where EEGLAB
does with `option_single = 1`: in every `eeg_checkset`, at the end of
`clean_windows`, and in the burst rejection of `clean_artifacts`.
`float32_rounding_full.patch` adds the same rounding to what every function of
the pipeline returns (loading, channel selection, re-reference, cleaning, ICA,
ICLabel flags, component removal, interpolation, epoching, baseline removal).
Both are measurement aids for issue 1182 and are never applied to the package.
The `single_full` variant ran on the 13 recordings on December 16 after the
other four, alone on the same cores.

## What ran on December 16, 2026

| | |
|---|---|
| Machine | jamming.ucsd.edu, Intel Core i9-13900K, Linux 6.8.0-138 x86-64, glibc 2.35 |
| Python | 3.12.13, the environment `/mnt/v1/arno/parity_ica/venv` |
| NumPy, SciPy | 2.5.5 (OpenBLAS 0.3.34), 1.18.1 (OpenBLAS 0.3.31.dev) |
| python-picard, ONNX Runtime | 0.8.2, 1.32.0 |
| pyFFTW | 0.15.1 (its FFTW reports version 3.3.5), in `fix1179/venv_fftw` |
| Pipeline | `run_pipeline_eegprep.py` of sccn/eegprep_parity_test at `0cc701ffc` |
| MATLAB reference | R2025b Update 7 (25.2.0.3360999), FFTW 3.3.8 sse2-avx, MKL 2024.1 |
| EEGLAB, clean_rawdata | develop `35712da9e`, master `3a1e36a90`, `option_single = 1` |
| Folder | `/mnt/v1/arno/parity_ica/fix1179` (`develop`, `fftw`, `single`, `both`, `single_full`) |

Every recording of a variant used the same commit and libraries. Each
recording ran on four cores and four BLAS threads: cores 1, 3, 5, 7 for
sub-001, 005, 009 and 013, cores 9 to 15 for sub-002, 006 and 010, cores 17 to
23 for sub-003, 007 and 011, cores 25 to 31 for sub-004, 008 and 012. The four
variants of a recording shared its cores. The command for one recording is
`taskset -c <cores> python -u observe.py python <recording>` in the variant
folder, with `PYTHONPATH` set to the variant's `src`.

In that run the `fftw` and `both` variants used a draft of the FFTW code. Its
output is bit for bit the output of commit `5c5ec4d9e` (`exp9.py` in the
folder, and the rerun of sub-002 with this script).

The MATLAB reference was written on December 10, 2026, by
`observe.py matlab <recording>` through the MATLAB engine, into
`/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat`.
It needs `option_single = 1`. The option file in the home folder on jamming
sets 0, so the reference was not written again on December 16. What was
checked that day in MATLAB batch on sub-002: `clean_drifts` gives the saved
values bit for bit, and its output, cut with the saved channel and sample
selection, gives the saved samples of the cleaning step exactly.

The reference is not a default EEGLAB session. `observe.py matlab` calls
EEGLAB through the MATLAB bridge of EEGPrep (`eeglabcompat.py`,
`matlab_restore_input`), and the bridge assigns the input data as double
before every function. So every MATLAB function of the reference computed on
double data, whatever `option_single` says. `checks/matl_session.m` runs the
same calls in a session that holds single data (`option_single = 1`, a private
copy of the reference EEGLAB with that line appended to `eeglab_options.m`).
On sub-001, 002 and 009 it gives the reference bit for bit at cleaning and
component removal, the ICA within 4e-15 and the same ICLabel classes. At
interpolation 10% to 43% of the samples are more than one float32 step from
the reference, 1.3e-4 microvolts at most: `eeg_interp` computes in single there.

`results/per_step.csv` holds one row per variant, recording and step of the
December 16 runs: the two ICA errors, the ICLabel changes, and for the step the
largest float32 distance, the samples over one step and the largest difference
in microvolts.

## Numbers to expect for sub-002

| Variant | ICA unmixing | ICA mixing | ICLabel changed | Cleaning: largest float32 distance (samples over one step) |
|---|---:|---:|---:|---:|
| `develop` | 3.325e-09 | 2.510e-09 | 0/33 | 33 (6) |
| `fftw` | 3.885e-11 | 2.966e-11 | 0/33 | 5 (1) |
| `single` | 3.325e-09 | 2.510e-09 | 0/33 | 33 (6) |
| `both` | 3.885e-11 | 2.966e-11 | 0/33 | 5 (1) |

The ICA numbers depend on the number of BLAS threads. With one thread
(`--blas-threads 1`) the `develop` row reads 3.342e-09 and 2.523e-09, as on
December 10. In seven recordings the thread count alone moves the ICA
matrices of EEGPrep by 2e-6 to 6e-5.

## Other checks

In `checks/`, run from `/mnt/v1/arno/parity_ica/fix1179` on jamming:

- `savechain.py <variant> <recording>`, with `PYTHONPATH` set to the variant's
  `src`: the chain run from the cleaned dataset kept in memory and from the
  same dataset saved and reloaded (issue 1182).
- `matl_session.m`, with `SUB=<recording> matlab -batch "run('matl_session.m')"`:
  the single precision EEGLAB session described above. `session_ica.py`
  compares its ICA and ICLabel output with the reference.
- `matl_step3.m`, with `SUB`, `PLANNER` (`estimate` or `measure`) and `TAG`:
  the cleaning step of MATLAB with the chosen FFT planner.
- `matl_interp.m`: the interpolation of MATLAB on single and on double input.

Kept only in the folder on jamming: `mat_compare.py`, `dtype_trace.py` and
`dtype_sweep.py` (the precision of the data each function returns).

## Smallest input

`repro.m`, `repro.py` and `repro2.py` in the folder on jamming filter one flat
channel of 253,170 microvolts (3,200 samples at 256 Hz). Against MATLAB:
1.45e-10 microvolts on develop, 5.09e-11 with FFTW, and 0 with FFTW and
MATLAB's own filter coefficients.

## Error plots from the raw files (December 17, 2026)

Arno asked for the error as a picture, and for a change to EEGPrep or EEGLAB
where the error is not within bounds. `results/raw_error_plots/` holds the
figures, the numbers behind them (`data/`) and the tables (`tables.md`).
Nothing changed on develop, in EEGLAB, in clean_rawdata or in the parity
test: every script below works on copies in
`/mnt/v1/arno/parity_ica/fix1179/dec17` on jamming.

What they show, for the 12 recordings (sub-012 apart):

- Step 3 (cleaning): largest difference 1.9e-6 microvolts over 106.7 million
  samples. Within the agreed 1e-5 microvolts.
- Steps 5 to 7: largest 3.3e-4 microvolts, largest RMS 1.7e-5. Within the
  1e-3 microvolts that Arno agreed for these steps on December 17, 2026, in
  12 of 12, and inside the present values of `verify.py` of
  `sccn/eegprep_parity_test` (5e-4 largest, 5e-5 RMS). Samples over 1e-5
  microvolts in 8, 9 and 9 recordings.
- Two causes, no porting error. Picard stops at a slightly different point in
  each program (tolerance 1e-7). And both programs compute the back projection
  of `pop_subcomp` in single precision (`pop_subcomp.m` line 175), which two
  math libraries do not round alike.
- No change is needed for the agreed thresholds. With a Picard tolerance of
  1e-9 or tighter on both sides and the back projection in double on both
  sides, step 5 is under 1e-5 microvolts in the three recordings tested. Each
  change alone is not enough.
- In memory against saved and reloaded, EEGPrep alone: same size of
  differences in 10 recordings, another ICA solution in sub-008 and sub-013,
  also with a Picard tolerance of 1e-9 (two local optima).
- sub-012: 96 s of signal, then every channel constant for 662 s. The cleaning
  keeps only the constant part, so no event is left. It is excluded from the
  comparison and marked as excluded (Arnaud Delorme, December 17, 2026: "Yes,
  exclude subject 12 and mark it as excluded.").

Scripts in `checks/`, in the order they ran (parity venv, `PYTHONPATH` on the
develop source `fix1179/develop/src`, 4 threads on fixed cores):

- `errdist.py OUT.json LABEL A_PATTERN B_PATTERN STEPS`: the distribution of
  the difference between two sets of saved files (histograms, quantiles,
  largest, RMS, relative to the standard deviation of the channel).
  `data/dist_develop.json` is EEGPrep develop against the reference.
- `swapin.py <recording>`: each EEGPrep step alone on the EEGLAB file of the
  step before. `data/dist_swapin.json`.
- `savechain2.py <recording>`: the chain on the cleaned data kept in memory
  and on the same data saved and reloaded. `data/savechain/`.
  `selfica.py <recording> [TOL MAXIT]` repeats the ICA part with component
  matching, with the default or another Picard tolerance.
- `run_side.sh` runs the two scripts above for the 12 recordings.
- `matl_tight.m` (`SUB`, `TOLS`, `MAXIT`) and `py_tight.py <recording>
  own|matlab MAXIT TOL...`: steps 4 to 7 with another Picard tolerance, in
  MATLAB and in EEGPrep. `run_tight.sh` and `run_tight2.sh` are the runs of
  December 17. `tight_compare.py OUT.json <recordings>` compares the two sides
  and checks the controls (`data/tight.json`).
- `matl_subcomp.m`: step 5 of MATLAB in a double precision session, from the
  reference step 4 files. `subcomp_check.py <recording> <removed>` recomputes
  the back projection in NumPy, in double and in single.
  `double_projection.py OUT.json <recordings>` compares step 5 of the two
  sides with the back projection in double (`data/double_projection.json`).
- `sub012_fig.py`: the signal, the events and the kept samples of sub-012.
- `make_raw_error_plots.py DATA_FOLDER OUT_PREFIX` draws the PDF and the PNG
  files from `data/`, and `make_tables.py DATA_FOLDER` prints `tables.md`.
  Both run anywhere with NumPy and Matplotlib.

Controls of the Picard experiment: with the default tolerance `matl_tight.m`
gives the reference files bit for bit at steps 5 to 7, and `py_tight.py`
gives the EEGPrep files of December 16 bit for bit. The run of EEGPrep on
the EEGLAB cleaned file of sub-001 at 1e-12 was stopped after 541 iterations
(gradient 1.4e-11) and is not in the tables.

## EEGLAB in single and in double precision, and the sub-012 checks (December 17, 2026)

Scripts in `checks/`, run from `/mnt/v1/arno/parity_ica/fix1179/dbl` on jamming.
Results in `results/dec17_double_and_sub012/`.

- `matl_chain.m` with `MODE` (`single` or `double`), `CHAIN` (`reload` or
  `memory`) and `SUB`: the seven steps in a real EEGLAB session. `single` uses
  the private copy whose `eeglab_options.m` ends with `option_single = 1`.
  `double` uses the reference checkout and the option file EEGLAB finds
  (`option_single = 0` on jamming). The script stops if the option is not the
  one asked for. `memory` keeps the dataset in memory between steps, `reload`
  saves and reloads it. `TRIM=24576` cuts the input first (sub-012).
  `run_chains.sh` runs the four chains on the 13 recordings, four cores each.
- `chains_table.py SUB ...` writes `chains_table.csv`: each chain against the
  December 10 reference, against the other chains and against EEGPrep develop.
- `chain_py.py SUB OUT [--trim N] [--stop STEP]`: the EEGPrep chain with every
  step saved and reloaded. `PYTHONPATH` selects the source.
- `flat_check.py`: the longest stretch where all channels are constant at the
  same time, in the 13 inputs.
- `cmp.py A B STEPS SUBS`: two saved chains sample by sample.
- `run_sub012.sh`: the checks of the three sub-012 investigations of issue 1179
  (`sub012_checks.txt`). `src_preasr` is a copy of the develop source without
  the lines `# Reject bad periods from the ASR-repaired dataset (BUR).` and
  `EEG = BUR` of `clean_artifacts.py`.

Only sub-001 to sub-005 ran in the four chains, plus three chains of sub-006.
`double reload` of sub-003 crashed at start (`malloc(): unaligned tcache chunk
detected`). From 11:50 AM on, MATLAB on jamming asked for a MathWorks sign-in
and the other runs did not start. The sub-012 cut in the single precision
session did not run for the same reason.

## runica instead of Picard (December 17, 2026)

Arnaud Delorme asked for the same comparisons with runica, to see whether
sub-008 and sub-013 keep their problem. Results in `results/dec17_runica`.

- `checks/savechain_runica.py SUB` is `savechain2.py` with
  `eeg_runica(E, extended=1)`: EEGPrep develop in memory (float64) against saved
  and reloaded (float32). `checks/run_runica.sh` runs the 12 recordings on
  jamming, two cores each (14 minutes). Table
  `memory_vs_reloaded_picard_runica.csv`, with the Picard rows of `savechain2.py`.
  runica: ICA matrices within 1.3e-6, no ICLabel class changed, largest sample
  difference 1.1e-5 uV in the 12 recordings. Picard: sub-008 0.61 and 2.1 uV,
  sub-013 0.32 and 1.3 uV, the ten others up to 3.8e-4 uV.
- EEGLAB against EEGPrep on the Mac, steps 4 to 7, 12 recordings: branch
  `agent/ica-option` of `sccn/eegprep_parity_test` (`PARITY_ICA=runica`), from
  the step 2 and 3 files of jamming (EEGLAB reference of December 10, EEGPrep
  develop of December 16), EEGLAB `develop` f958b876e with `option_single = 1`,
  EEGPrep `develop` ac279a2ee, MATLAB R2025b. Summary
  `mac_eeglab_vs_eegprep_runica.md`: Amari distance 0.000000, same components
  removed, largest difference 2.3e-5 uV at steps 5 to 7.
- `checks/cmp_nov28.py`: the reloaded branch above against the EEGLAB runica
  files of November 28, 2026 on jamming (`/mnt/v1/arno/parity_ica/runica`),
  `cmp_nov28.json`. 11 recordings with the same cleaned samples: largest
  difference 6.2e-5 uV. sub-008 had one more sample on November 28 and cannot
  be compared.

MATLAB on jamming still asked for a sign-in, so EEGLAB did not run on Linux.
The home `eeg_options.m` of the Mac has `option_memmapdata = 1`, which stops
the EEGLAB side at the first load: the Mac run used a private copy of EEGLAB
whose `eeglab_options.m` ends with `option_memmapdata = 0; option_single = 1;`.

## Issue 1182: memory equals saved and reloaded (December 17, 2026)

Pull request 1208 (branch `agent/issue-1182`, commit `f2d1938cb`) makes
`option_single` effective. This run checks it on the 12 recordings (sub-012
is excluded), on jamming, 4 cores per run.

```bash
D=/mnt/v1/arno/parity_ica/fix1179/dbl
# source tree of the commit, without the vendored EEGLAB
git archive f2d1938cb src/eegprep | tar -x -C $D/src_f2d1938cb --strip-components=1
cd $D && SRC=$D/src_f2d1938cb TAG=f2d1938cb ./run_1182.sh   # 12 minutes
/mnt/v1/arno/parity_ica/venv/bin/python m1182.py f2d1938cb
```

- `checks/run_1182.sh`: for each recording, `chain_py.py` twice. Once with a
  save and reload after every step, once with `--memory` (every step is
  saved, the chain goes on with the dataset kept in memory).
- `checks/m1182.py TAG`: compares the saved steps 3 to 7 of the reload chain
  with the MATLAB reference of December 10 and with develop (`c7bb5b1a6`,
  `fix1179/develop/python_eegprep`), and the memory chain with the reload
  chain. Also the unmixing matrices and the ICLabel classes.
- `results/dec17_issue_1182/mf2d1938cb.md` and `.json`: the tables.
- `results/dec17_issue_1182/mfedde9813.md` and `.json`: the same run on the
  later commit `fedde9813` (TAG and SRC changed accordingly), after
  `clean_artifacts` was changed to compute its stages in double and round once
  at its end. The tables are the same, number for number.
- `results/dec17_issue_1182/md5878a88a.md` and `.json`: the same run on the
  final commit of the pull request, `d5878a88a`. Same tables again.

Result. Reload chain against develop: identical at every step in the 12
recordings. Memory chain against reload chain: identical at every step in the
12 recordings, same unmixing matrices and same ICLabel output, sub-008 and
sub-013 included. On develop the two chains differed by up to 3.8e-4 uV and
reached another ICA solution in sub-008 and sub-013. Against the MATLAB
reference nothing moves: 1.9e-6 uV at step 3, 3.3e-4 uV at steps 5 to 7,
unmixing matrices within 1.1e-4, no ICLabel class changed.

`chain_py.py` with the develop source gives the files of the harness for
sub-001 bit for bit (steps 3 to 7), so it stands for the harness here.
Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1.

### eeg_interp in double precision (commit `beca0d0af`, EEGLAB issue 1039)

Arno decided on December 17, 2026 that `eeg_interp` computes in double
precision in both programs. EEGPrep does from commit `beca0d0af` of pull
request 1208. EEGLAB develop (`115e63f5d`) does not yet (sccn/eeglab issue
1039), so the EEGLAB side was run twice, in a real session with
`option_single = 1` (the private copy `fix1179/eeglab_single`, whose
`eeg_interp.m`, `pop_epoch.m`, `pop_rmbase.m` and `eeg_checkset.m` are byte
for byte those of `115e63f5d`):

- `checks/matl_interp1208.m`, `VARIANT=today`: steps 6 and 7 from the step 5
  file of the December 10 reference, with `eeg_interp.m` of develop.
- The same with `VARIANT=fix`: a local copy of `eeg_interp.m` first on the
  path, with `double()` on the data given to the interpolation
  (`checks/eeg_interp_double.diff`). This stands for EEGLAB with the fix until
  the pull request of issue 1039 exists.
- `checks/py_interp1208.py`: EEGPrep `eeg_interp` alone on the same step 5
  files, with the source before (`d5878a88a`) and after (`beca0d0af`).
- `checks/m1208interp.py beca0d0af d5878a88a`: the tables,
  `results/dec17_issue_1182/m1208interp_beca0d0af.md` and `.json`.
  `mbeca0d0af.md` is the usual table of `m1182.py` for the new commit.

```bash
cd /mnt/v1/arno/parity_ica/fix1179/dbl
SUBS="sub-001 sub-002 sub-003 sub-004 sub-005 sub-006 sub-007 sub-008 sub-009 sub-010 sub-011 sub-013"
VARIANT=today SUBS="$SUBS" matlab -batch "run('matl_interp1208.m')"
VARIANT=fix SUBS="$SUBS" matlab -batch "run('matl_interp1208.m')"
PYTHONPATH=$PWD/src_beca0d0af python py_interp1208.py same_beca0d0af $SUBS
PYTHONPATH=$PWD/src_d5878a88a python py_interp1208.py same_d5878a88a $SUBS
SRC=$PWD/src_beca0d0af TAG=beca0d0af ./run_1182.sh
python m1208interp.py beca0d0af d5878a88a
```

Result on the 12 recordings, largest difference in microvolts.

| | step 6 | step 7 |
|---|---:|---:|
| EEGPrep `beca0d0af` against `d5878a88a` (steps 3 to 5 identical) | 1.1e-5 | 1.1e-5 |
| EEGLAB with the fix against the December 10 reference | identical | identical |
| EEGLAB today against EEGLAB with the fix | 1.3e-4 | 1.2e-4 |
| Chain, `d5878a88a` against EEGLAB today | 2.7e-4 | 3.3e-4 |
| Chain, `beca0d0af` against EEGLAB today | 2.7e-4 | 3.3e-4 |
| Chain, `beca0d0af` against EEGLAB with the fix | 2.7e-4 | 3.3e-4 |
| `eeg_interp` alone, `d5878a88a` against EEGLAB today | 1.3e-4 | |
| `eeg_interp` alone, `d5878a88a` against EEGLAB with the fix | 1.1e-5 | |
| `eeg_interp` alone, `beca0d0af` against EEGLAB today | 1.3e-4 | |
| `eeg_interp` alone, `beca0d0af` against EEGLAB with the fix | 9.5e-7 | |

The chain numbers are set by the ICA of step 4 in the recordings where the
two programs stop at slightly different Picard iterates. In the four
recordings where step 5 agrees to one float32 step (sub-002, 004, 007, 010),
the chain is 6.4e-5 to 1.1e-4 from EEGLAB today before and after the change,
and 9.5e-7 from EEGLAB with the fix. On identical input and with the fix on
both sides, at most 2 samples of a recording are more than one float32 step
apart, and 2 to 27 samples differ at all, of 7.7 to 12.4 million.

The December 10 reference was made through the MATLAB bridge, which hands
double data to every function. That is why it already equals EEGLAB with the
fix at steps 6 and 7. The memory chain equals the reload chain at every step.

Which `option_single` each EEGLAB result had (checked December 17, after
`~/eeg_options.m` on jamming was found with `option_single = 0`, unchanged
since December 5 by its change time):

- December 10 reference: each of its 13 logs says `EEGLAB option_single = 1`
  (`run/log/matlab-sub-*.log`, asserted by `observe.py`). Its files equal a
  real session with `option_single = 1` (`dbl/single_reload`, sub-001 to 005)
  bit for bit at steps 3 and 5. A real session with `option_single = 0`
  (`dbl/double_reload`) differs from it at step 5 by 3.1e-5 to 4.6e-5 uV in
  the three recordings of five where components are removed. So the reference
  behaves as `option_single = 1`, with double data at the interpolation.
- Not explained: on December 17 the same bridge start on jamming reads
  `option_single = 0` from the home file. A reference written again there
  today would not be the December 10 one at step 5.
- `mat_today` and `mat_fix`: `option_single = 1`, forced in the private copy,
  printed and checked by `matl_interp1208.m`. Input and output class single in
  the 12 recordings.

## Files

- `rerun.py`: the command above.
- `observe.py`: runs the pipeline and keeps the ICLabel scores before
  component removal (from the December 10 diagnosis).
- `measure.py`: the three parity numbers from the saved files (same origin).
- `float32_rounding.patch`, `float32_rounding_full.patch`: the rounding points
  of the `single`, `both` and `single_full` variants.
