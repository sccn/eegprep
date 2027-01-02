# EEG_HELPSTUDY - Group data (STUDY) functions

EEGPrep exposes STUDY/group-level session surfaces for workflows that are
implemented on this branch and marks later STUDY work explicitly in the menu
inventory.

Implemented STUDY actions:

- `pop_study`: create a STUDY structure from loaded `ALLEEG` datasets.
- `pop_studywizard`: browse for dataset files and create a STUDY.
- `pop_studyerp`: create a simple ERP STUDY.
- `pop_loadstudy`: load an EEGPrep `.study` JSON file.
- `pop_savestudy`: save the current STUDY.
- `pop_precomp`: precompute channel or component ERP, spectrum, ERSP, and ITC measures.
- `pop_chanplot`: plot cached channel or parent-cluster component measures.
- `pop_preclust`: build ICA component preclustering arrays.
- `pop_clust`: cluster preclustered ICA components.
- `pop_clustedit`: edit clusters and plot cluster summaries.
- `pop_importgroupvar`, `pop_listfactors`, and `std_builddesignmat`: manage
  STUDY design variables and deterministic design matrices.
- `std_limodesign`: build LIMO-compatible categorical and continuous design
  matrices from factors and trial metadata.
- `std_pac`, `std_readpac`, and `std_pacplot`: compute, read, and plot
  EEGPrep-owned STUDY PAC caches for channel workflows.
- `std_prepare_neighbors`: create distance-based channel-neighbor structures
  and LIMO-compatible adjacency matrices.
- `std_interp`: interpolate requested missing channels across STUDY datasets.
- `std_checkfiles`, `std_checkdatasession`, `std_uniformfiles`, and
  `std_uniformsetinds`: audit loaded dataset and cached measure consistency.

A saved STUDY contains metadata. For saved datasets, pop_precomp writes
channel and component measures beside the datasets. After pop_loadstudy,
the readers and plots reuse these files. Unsaved datasets keep measures
only in memory.

`pop_limo` fits standalone first-level OLS, robust WLS, and IRLS models from
the active design. `pop_limoresults` computes core contrasts and group
statistics; `std_readfilelimo` reloads EEGPrep's versioned `.npz` output.

`pop_limo` fits only epoched time-domain data (`measure="daterp"` or `"erp"`).
Group ANOVA supports one independent or one repeated factor. Multiple factors
and factorial repeated measures require external tools. EEGPrep does not
provide bootstrap inference, TFCE, MATLAB LIMO `.mat` interchange, LIMO
plots or dialogs, or the external `limo_*` toolbox functions.

`std_dipplot` plots existing
`EEG.dipfit.model` values by STUDY cluster and returns selected coordinates,
moments, residual variances, and centroids. The broader
`std_dipoleclusters` workflow remains behind the DIPFIT/FieldTrip backend
boundary.

See also: POP_STUDY, POP_PRECOMP, POP_CHANPLOT, POP_LOADSTUDY, POP_SAVESTUDY, POP_PRECLUST, POP_CLUST, POP_CLUSTEDIT, STD_PAC
