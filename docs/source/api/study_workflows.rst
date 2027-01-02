.. _api_study_workflows:

STUDY Workflows
===============

Group-level STUDY functions for design, clustering, measures, and plotting.

The Add variable editor lists the available factors above their values.
Each list spans three rows so several entries remain visible.

The design editor opens existing EEGLAB designs with empty variable slots
and groups their independent variables in a titled panel.

The clustering dialog suggests the average number of selected ICA components
per dataset, rounded up. Select **Separate outliers** to edit the threshold.

The preclustering editor aligns the measure, PCA and weight entries in rows.
Select a measure to enable its parameters.

Study Setup and Validation
--------------------------

.. autosummary::
   :toctree: generated/

   eegprep.std_addvarlevel
   eegprep.std_builddesignmat
   eegprep.std_checkconsist
   eegprep.std_checkdatasession
   eegprep.std_checkdatasetinfo
   eegprep.std_checkdesign
   eegprep.std_checkfiles
   eegprep.std_checkset
   eegprep.std_combtrialinfo
   eegprep.std_editset
   eegprep.std_findgroupvars
   eegprep.std_maketrialinfo
   eegprep.std_rebuilddesign
   eegprep.std_selectdataset
   eegprep.std_uniformfiles
   eegprep.std_uniformsetinds

Clustering
----------

``corrmap`` performs two-pass, polarity-invariant component matching against a
template scalp map. Its average templates are RMS-normalized so arbitrary ICA
column scale cannot bias which components are selected on the second pass.
Datasets must use the same labelled montage; use ``std_interp`` first when
montages differ. ``pop_corrmap`` is the history-producing scripted wrapper.

.. autosummary::
   :toctree: generated/

   eegprep.corrmap
   eegprep.pop_corrmap
   eegprep.std_apcluster
   eegprep.std_centroid
   eegprep.std_clustplot
   eegprep.std_createclust
   eegprep.std_dipoleclusters
   eegprep.std_findoutlierclust
   eegprep.std_mergeclust
   eegprep.std_moveoutlier
   eegprep.std_preclust
   eegprep.std_readtopo
   eegprep.std_rejectoutliers
   eegprep.std_renameclust

Measures
--------

.. autosummary::
   :toctree: generated/

   eegprep.std_erpplot
   eegprep.std_erspplot
   eegprep.std_interp
   eegprep.std_itcplot
   eegprep.std_precomp
   eegprep.std_readdata
   eegprep.std_readfile
   eegprep.std_readerp
   eegprep.std_readersp
   eegprep.std_readfilelimo
   eegprep.std_readitc
   eegprep.std_readspec
   eegprep.std_specplot
   eegprep.std_topoplot

Plot and Statistics Parameters
------------------------------

.. autosummary::
   :toctree: generated/

   eegprep.pop_dipparams
   eegprep.pop_erpimparams
   eegprep.pop_erpparams
   eegprep.pop_erspparams
   eegprep.pop_specparams
   eegprep.pop_statparams
   eegprep.std_stat

Plotting
--------

.. autosummary::
   :toctree: generated/

   eegprep.std_dipplot
   eegprep.std_pacplot

Other
-----

.. autosummary::
   :toctree: generated/

   eegprep.std_findsameica
   eegprep.std_getindvar
   eegprep.std_gettrialsind
   eegprep.std_indvarmatch
   eegprep.std_limo
   eegprep.std_limodesign
   eegprep.std_limoresults
   eegprep.std_makedesign
   eegprep.std_movecomp
   eegprep.std_pac
   eegprep.std_prepare_neighbors
   eegprep.std_readpac
   eegprep.std_rmalldatafields
   eegprep.std_rmdat
   eegprep.std_savedat
   eegprep.std_saveindvar
   eegprep.std_selectdesign
   eegprep.std_selsubject
   eegprep.std_substudy
