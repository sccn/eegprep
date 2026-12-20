function pop_jointprob_reference(eeglab_root, output_file)
% EEGLAB statistics and flags of pop_jointprob for tests/test_rejection_workflows.py,
% on eeglab_data_epochs_ica.set with EEGLAB's default options (option_single = 1:
% eeg_checkset fills EEG.icaact with (icaweights*icasphere)*data in single).
% EEGLAB 7620314bc9d44ae56881d2ab2fcc0485b10bb24f (pop_jointprob.m, jointprob.m,
% realproba.m and eeg_getica.m are unchanged up to 4ef2319ec, where this file was run).
% Regenerate after adding this directory to a headless MATLAB path:
% pop_jointprob_reference('/path/to/eeglab', '/path/to/tests/matlab/pop_jointprob_reference.mat');

addpath(eeglab_root);
eeglab('nogui');
eeglab_options;
assert(option_single == 1, 'EEGLAB must run with its default option_single = 1');
EEG = pop_loadset(fullfile(eeglab_root, 'sample_data', 'eeglab_data_epochs_ica.set'));
assert(isa(EEG.icaact, 'single'), 'EEG.icaact must be the single precision activations');

out = struct();
out = run(out, 'all_channels_', EEG, 1, 1:32, 3, 3, '');
out = run(out, 'ten_channels_', EEG, 1, 1:10, 3, 3, '');
out = run(out, 'all_components_', EEG, 0, 1:32, 5, 5, 'ica');
out = run(out, 'three_components_', EEG, 0, [3 8 12], 2, 2, 'ica');
save(output_file, '-struct', 'out', '-v6');
end

function out = run(out, prefix, EEG, icacomp, elecrange, locthresh, globthresh, ica)
EEG = pop_jointprob(EEG, icacomp, elecrange, locthresh, globthresh, 0, 0);
out.([prefix ica 'jpE']) = double(EEG.stats.([ica 'jpE']));
out.([prefix ica 'jp']) = double(EEG.stats.([ica 'jp'])(:)');
out.([prefix ica 'rejjp']) = double(EEG.reject.([ica 'rejjp']));
out.([prefix ica 'rejjpE']) = double(EEG.reject.([ica 'rejjpE']));
end
