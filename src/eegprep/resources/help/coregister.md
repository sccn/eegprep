# coregister

Coregisters EEG channel locations to a reference electrode montage and optional
head mesh for `headplot` spline setup.

The manual editor follows the EEGLAB workflow:

- user electrodes are shown in green;
- reference electrodes are shown in brown;
- the head mesh can be toggled on and off;
- labels and electrode subsets can be toggled;
- transform boxes edit the Talairach-model translation, rotation, and scale;
- `Align montages` fits a shared-scale transform to common labels;
- `Warp montage` fits the 9-parameter EEGLAB-style transform to common labels.

Press `Help me` for alignment instructions. To replace the current locations
with reference locations, use `Edit > Channel locations > Look up locs`, select
a head model, then select `No Co-Reg.` in DIPFIT.

With `helpmsg='on'`, the manual editor opens these instructions in a separate
`Co-register channel locations` window. You can keep it open while you work.
DIPFIT and `pop_headplot` enable this option. The default is `'off'`.
Programmatic `coregister` never opens a window.

Press `Ok` to return the transform to the calling dialog, or `Cancel` to leave
the original transform unchanged.

Programmatic `coregister` supports standalone `traditional` and
`globalrescale` fitting against common electrode labels. FieldTrip nonlinear,
rigid-body-only, and MATLAB manual-editor routes are not runtime dependencies
in EEGPrep; requests for unsupported methods fail clearly instead of invoking
external MATLAB toolboxes.
