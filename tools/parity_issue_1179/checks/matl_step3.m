% MATLAB against itself at the cleaning step: same code and input as the December 10 reference,
% with the FFT planner and the session's option_single as the only things that can differ.
E = '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/eeglab'; R = '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat';
sub = getenv('SUB'); planner = getenv('PLANNER'); tag = getenv('TAG');
addpath(E); eeglab('nogui');
eeglab_options; fprintf('option_single in this session: %d, planner %s, threads %d\n', option_single, planner, maxNumCompThreads);
fftw('planner', planner);
EEG = pop_loadset('filename', [sub '_run-1_step2.set'], 'filepath', R);
fprintf('class after loading: %s\n', class(EEG.data));
EEG = clean_artifacts(EEG, 'FlatlineCriterion', 5, 'ChannelCriterion', 0.8, 'LineNoiseCriterion', 4, 'Highpass', [0.25 0.75], ...
    'BurstCriterion', 20, 'WindowCriterion', 0.25, 'BurstRejection', 'on', 'Distance', 'Euclidian', 'WindowCriterionTolerances', [-Inf 7]);
fprintf('class after cleaning: %s, size %d x %d\n', class(EEG.data), size(EEG.data, 1), size(EEG.data, 2));
out = '/mnt/v1/arno/parity_ica/fix1179/mat_step3';
if ~exist(out, 'dir'), mkdir(out); end
data = single(EEG.data); labels = {EEG.chanlocs.labels};
save(fullfile(out, [sub '_' tag '.mat']), 'data', 'labels', '-v7.3');
fprintf('DONE %s %s\n', sub, tag);
