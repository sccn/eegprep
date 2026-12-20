function pop_rejkurt_reference(eeglab_root, output_file)
% EEGLAB statistics of pop_rejkurt with a subset of channels or components, for
% tests/test_rejection_workflows.py, on eeglab_data_epochs_ica.set with EEGLAB's
% default options (option_single = 1).
% EEGLAB 7620314bc9d44ae56881d2ab2fcc0485b10bb24f (pop_rejkurt.m and rejkurt.m are
% unchanged up to 4ef2319ec, where this file was run).
% Regenerate after adding this directory to a headless MATLAB path:
% pop_rejkurt_reference('/path/to/eeglab', '/path/to/tests/matlab/pop_rejkurt_reference.mat');

addpath(eeglab_root);
eeglab('nogui');
eeglab_options;
assert(option_single == 1, 'EEGLAB must run with its default option_single = 1');
EEG = pop_loadset(fullfile(eeglab_root, 'sample_data', 'eeglab_data_epochs_ica.set'));

out = struct();
CHANS = pop_rejkurt(EEG, 1, 1:10, 3, 3, 0, 0);
out.channels_kurtE = double(CHANS.stats.kurtE);
out.channels_kurt = double(CHANS.stats.kurt(:)');
out.channels_rejkurt = double(CHANS.reject.rejkurt);
out.channels_rejkurtE = double(CHANS.reject.rejkurtE);
COMPS = pop_rejkurt(EEG, 0, [3 8 12], 2, 2, 0, 0);
out.components_icakurtE = double(COMPS.stats.icakurtE);
out.components_icakurt = double(COMPS.stats.icakurt(:)');
out.components_icarejkurt = double(COMPS.reject.icarejkurt);
out.components_icarejkurtE = double(COMPS.reject.icarejkurtE);
save(output_file, '-struct', 'out', '-v6');
end
