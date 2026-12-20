# pop_dipfit_gridsearch

Run a coarse DIPFIT grid search for ICA components.

EEGPrep scans the requested 3-D grid, fits the best moment at each candidate inside the head model, stores `posxyz`, `momxyz`, `rv`, `diffmap`, `sourcepot`, and `datapot` in `EEG["dipfit"]["model"]`, and rejects component fits above the residual-variance threshold. The dialog uses centimeters for CTF coordinates or MEG channels. Its default range is −8.5 to 8.5 cm in x and y and 0 to 8.5 cm in z. On submission EEGPrep converts the entered axes to the head model’s declared unit. Explicit command arguments and the saved history use head model coordinates. For other datasets the default grid is `linspace(-85,85,24)` in x and y and `linspace(0,85,12)` in z.

With `standardBEM`, candidates are kept when they fall inside the brain mesh and the leadfield is the packaged dipoli model. `standardBESA` uses the four-shell BESA leadfield and keeps candidates inside the brain shell.
