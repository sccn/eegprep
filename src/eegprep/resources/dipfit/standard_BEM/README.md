# Standard MNI MRI Resource

`standard_mri_mni.npz` is an EEGPrep-packaged conversion of the MNI standard
MRI volume distributed by SCCN's DIPFIT plugin as
`standard_BEM/standard_mri.mat`.

The NPZ contains the fields needed for native Python dashboard rendering:

- `anatomy`: 3-D uint8 MRI anatomy volume
- `transform`: voxel-to-MNI homogeneous transform
- `xgrid`, `ygrid`, `zgrid`: 1-based MRI grid coordinates from the source file

It is used for visualization of localized dipoles in viewprops dashboards.
It is not the volume conductor.

`standard_vol.npz` is the DIPFIT `standard_BEM/standard_vol.mat` dipoli model
distributed with the plugin (MATLAB 5 file dated 2012-03-09, three
compartments, conductivities 0.33 / 0.004125 / 0.33 S/m, and the 3000 by 3000
system matrix). EEGPrep applies that matrix to EEG electrodes. It does not
rebuild it. Triangle indices in the NPZ are the original one-based MATLAB
indices. `elec/standard_1005.elc` is the DIPFIT template electrode file for
this model (ASA, millimetres, no separate copyright header).

The MRI and volume come from `sccn/dipfit` commit `b0b660e`. The volume is derived
from the same MNI anatomy as the MRI. The electrode file is an exact copy from
commit `a16281c`, which places O9 on the left and O10 on the right and sets the
position count to 348. The accompanying `standard_mri_license.txt` preserves
the MNI permission notice used for these packaged resources.

## Standard electrode positions for BIDS import

`elec/standard_1005_als.mat` contains all 348 positions from the same
`standard_1005.elc` file in the EEGLAB frame (nose along +X). Storing the
converted template preserves the double precision values from EEGLAB's
spherical conversion and rotation. The BIDS loader uses this template
when repairing SET labels so generated names such as E3 do not select an
EGI cap.

To reproduce it, start EEGLAB e387145d with DIPFIT 11b264a4 in MATLAB R2025b
and run the following commands in the output directory.

```matlab
dipfitdefs
D = struct('data', [], 'chaninfo', struct('nosedir', '+Y'));
D.chanlocs = readlocs(template_models(2).chanfile, 'defaultelp', 'BESA');
[~, ~, locs] = eeg_checkchanlocs(D);
fields = {'labels','theta','radius','X','Y','Z','sph_theta','sph_phi','sph_radius'};
locs = rmfield(locs, setdiff(fieldnames(locs), fields));
save('standard_1005_als.mat', 'locs', '-v7');
```
