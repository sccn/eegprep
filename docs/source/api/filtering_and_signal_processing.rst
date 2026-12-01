.. _api_filtering_and_signal_processing:

Filtering and Signal Processing
===============================

FIR filter design, filtering helpers, and window functions.

``pop_xfirws`` enables the beta field for Kaiser windows in the windowed sinc
filter exporter. Changing the window clears the previous beta. The deviation
from the beta estimator is passed to the filter order estimator.

``dftfilt3`` accepts ``cycleinc``, ``winsize``, and ``timesupport`` as keywords
or positional name/value pairs. Defaults are linear cycle spacing, a
variable-length Morlet wavelet, and a time support of seven standard
deviations. ``type`` is not an option.

.. autosummary::
   :toctree: generated/

   eegprep.blockave
   eegprep.dftfilt
   eegprep.dftfilt2
   eegprep.dftfilt3
   eegprep.design_eegfiltnew
   eegprep.eegfilt
   eegprep.env
   eegprep.fir_filterdcpadded
   eegprep.firfiltreport
   eegprep.firfiltsplit
   eegprep.firgauss
   eegprep.firws
   eegprep.firwsord
   eegprep.getipsph
   eegprep.invfirwsord
   eegprep.invkaiserbeta
   eegprep.kaiserbeta
   eegprep.minphaserceps
   eegprep.movav
   eegprep.plotfresp
   eegprep.rmart
   eegprep.rmsave
   eegprep.windows
