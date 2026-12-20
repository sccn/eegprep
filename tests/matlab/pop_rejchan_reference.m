function pop_rejchan_reference(eeglab_root, output_file)
% EEGLAB measures of pop_rejchan for the 'spec' and 'std' cases of
% tests/test_rejection_workflows.py, computed on the EEGLAB sample datasets with
% EEGLAB's default options (option_single = 1).
% EEGLAB 7620314bc9d44ae56881d2ab2fcc0485b10bb24f (pop_rejchan.m, pop_spectopo.m and
% spectopo.m are unchanged up to 4ef2319ec, where this file was run).
% Regenerate after adding this directory to a headless MATLAB path:
% pop_rejchan_reference('/path/to/eeglab', '/path/to/tests/matlab/pop_rejchan_reference.mat');

addpath(eeglab_root);
eeglab('nogui');
eeglab_options;
assert(option_single == 1, 'EEGLAB must run with its default option_single = 1');
maxNumCompThreads(1);
cont = pop_loadset(fullfile(eeglab_root, 'sample_data', 'eeglab_data.set'));
epochs = pop_loadset(fullfile(eeglab_root, 'sample_data', 'eeglab_data_epochs_ica.set'));
% Above 20 Hz the mean spectrum falls below -20 dB, which EEGLAB treats as filtered out.
lowpass = pop_eegfiltnew(cont, [], 20);

out = struct();
[out.spec_norm, out.spec_norm_rejected] = run(cont, 'measure', 'spec', 'norm', 'on', 'threshold', 5, 'freqrange', [1 50]);
[out.epochs_spec_norm, out.epochs_spec_norm_rejected] = run(epochs, 'measure', 'spec', 'norm', 'on', 'threshold', 5, 'freqrange', [1 50]);
[out.spec_norm_two_thresholds, out.spec_norm_two_thresholds_rejected] = run(cont, 'measure', 'spec', 'norm', 'on', 'threshold', [-2 2], 'freqrange', [1 50]);
[out.spec_raw_two_thresholds, out.spec_raw_two_thresholds_rejected] = run(cont, 'measure', 'spec', 'norm', 'off', 'threshold', [-7 19.5], 'freqrange', [2.4 40.6]);
[out.spec_lowpass, out.spec_lowpass_rejected] = run(lowpass, 'measure', 'spec', 'norm', 'on', 'threshold', 2);
[out.std_two_thresholds, out.std_two_thresholds_rejected] = run(cont, 'measure', 'std', 'threshold', [25 35]);
save(output_file, '-struct', 'out', '-v6');
end

function [measure, rejected] = run(EEG, varargin)
[~, rejected, measure] = pop_rejchan(EEG, varargin{:}, 'indexonly', 'on');
measure = double(measure(:)');
rejected = double(rejected(:)');
end
