function rejection_component_reference(eeglab_root, output_file)
% EEGLAB results in component mode of the functions that share the ICA activations
% with pop_jointprob, for tests/test_rejection_workflows.py, on
% eeglab_data_epochs_ica.set with EEGLAB's default options (option_single = 1:
% eeg_checkset fills EEG.icaact with (icaweights*icasphere)*data in single).
% EEGLAB 7620314bc9d44ae56881d2ab2fcc0485b10bb24f, MATLAB R2025b on macOS (Apple silicon).
% Regenerate after adding this directory to a headless MATLAB path:
% rejection_component_reference('/path/to/eeglab', '/path/to/tests/matlab/rejection_component_reference.mat');

addpath(eeglab_root);
eeglab('nogui');
eeglab_options;
assert(option_single == 1, 'EEGLAB must run with its default option_single = 1');
EEG = pop_loadset(fullfile(eeglab_root, 'sample_data', 'eeglab_data_epochs_ica.set'));
assert(isa(EEG.icaact, 'single'), 'EEG.icaact must be the single precision activations');

out = struct();

tmp = pop_eegthresh(EEG, 0, 1:32, -10, 10, EEG.xmin, EEG.xmax, 0, 0);
out.eegthresh_all_icarejthresh = double(tmp.reject.icarejthresh);
out.eegthresh_all_icarejthreshE = double(tmp.reject.icarejthreshE);
tmp = pop_eegthresh(EEG, 0, [3 8 12], -8, 8, 0, 1, 0, 0);
out.eegthresh_three_icarejthresh = double(tmp.reject.icarejthresh);
out.eegthresh_three_icarejthreshE = double(tmp.reject.icarejthreshE);

tmp = pop_rejtrend(EEG, 0, 1:32, 128, 5, 0.3, 0, 0);
out.rejtrend_all_icarejconst = double(tmp.reject.icarejconst);
out.rejtrend_all_icarejconstE = double(tmp.reject.icarejconstE);

tmp = pop_rejspec(EEG, 0, 'elecrange', 1:32, 'threshold', [-25 25], 'freqlimits', [0 50], ...
    'method', 'fft', 'eegplotreject', 0, 'eegplotplotallrej', 0);
out.rejspec_fft_icarejfreq = double(tmp.reject.icarejfreq);
out.rejspec_fft_icarejfreqE = double(tmp.reject.icarejfreqE);
% the spectrum of three components in the first ten trials keeps the file small
out.rejspec_fft_specicaact = double(tmp.specicaact([3 8 12], :, 1:10));

tmp = pop_rejkurt(EEG, 0, 1:32, 5, 5, 0, 0);
out.rejkurt_all_icakurtE = double(tmp.stats.icakurtE);
out.rejkurt_all_icakurt = double(tmp.stats.icakurt(:)');
out.rejkurt_all_icarejkurt = double(tmp.reject.icarejkurt);
out.rejkurt_all_icarejkurtE = double(tmp.reject.icarejkurtE);

[pvaf, pvafs] = eeg_pvaf(EEG, [1 2 3], 'plot', 'off');
out.pvaf_three_pvaf = double(pvaf);
out.pvaf_three_pvafs = double(pvafs);

save(output_file, '-struct', 'out', '-v6');
end
