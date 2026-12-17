% Issue 1182, December 17, 2026: the seven step chain in a real EEGLAB session, with option_single 1 or 0, and with or
% without a save and reload between steps. MODE=single uses the private copy whose eeglab_options.m ends with
% option_single = 1. MODE=double uses the reference checkout and the option file found by EEGLAB (option_single = 0).
% Nothing is written to an option file. Every step is saved (float32, two files) so that all chains compare on disk.
mode = getenv('MODE'); chain = getenv('CHAIN'); sub = getenv('SUB');
R = '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat';
if strcmp(mode, 'single'), E = '/mnt/v1/arno/parity_ica/fix1179/eeglab_single'; want = 1;
else, E = '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/eeglab'; want = 0; end
trim = str2double(getenv('TRIM')); tag = ''; if trim > 0, tag = '_trim'; end
T = ['/mnt/v1/arno/parity_ica/fix1179/dbl/' mode '_' chain tag '/' sub];
if ~exist(T, 'dir'), mkdir(T); end
addpath(E); eeglab('nogui'); addpath(genpath([E '/plugins/picard']));
eeglab_options; fprintf('RESULT %s %s %s option_single %d, threads %d\n', sub, mode, chain, option_single, maxNumCompThreads);
if option_single ~= want, error('option_single is %d, wanted %d', option_single, want); end
reload = strcmp(chain, 'reload');
full = pop_loadset('filename', [sub '_run-1_step2.set'], 'filepath', R);
EEG = full; if trim > 0, EEG = pop_select(EEG, 'point', [1 trim]); end
fprintf('RESULT %s class after loading: %s\n', sub, class(EEG.data));
EEG = clean_artifacts(EEG, 'FlatlineCriterion', 5, 'ChannelCriterion', 0.8, 'LineNoiseCriterion', 4, 'Highpass', [0.25 0.75], ...
    'BurstCriterion', 20, 'WindowCriterion', 0.25, 'BurstRejection', 'on', 'Distance', 'Euclidian', 'WindowCriterionTolerances', [-Inf 7]);
EEG = keep(EEG, T, 3, reload, sub);
EEG = eeg_picard(EEG);
EEG = keep(EEG, T, 4, reload, sub);
u = double(EEG.icaweights) * double(EEG.icasphere); m = double(EEG.icawinv);
EEG = iclabel(EEG);
probs = EEG.etc.ic_classification.ICLabel.classifications;
EEG = pop_icflag(EEG, [NaN NaN; 0.9 1; 0.9 1; NaN NaN; NaN NaN; NaN NaN; NaN NaN]);
rej = find(EEG.reject.gcompreject);
fprintf('RESULT %s rejected components: %s\n', sub, mat2str(rej(:)'));
if ~isempty(rej), EEG = pop_subcomp(EEG, rej, 0); end
EEG = keep(EEG, T, 5, reload, sub);
EEG = eeg_interp(EEG, full.chanlocs, 'spherical');
EEG = keep(EEG, T, 6, reload, sub);
try
    EEG = pop_epoch(EEG, {'standard', 'oddball', 'oddball_with_reponse'}, [-0.5 1.0]);
    EEG = pop_rmbase(EEG, [-500 0]);
    EEG = keep(EEG, T, 7, reload, sub);
catch err
    fprintf('RESULT %s step 7 failed: %s\n', sub, err.message);
end
save(fullfile(T, 'ica.mat'), 'probs', 'u', 'm', 'rej', '-v7');
fprintf('RESULT %s DONE\n', sub);
function EEG = keep(EEG, T, step, reload, sub)
name = sprintf('step%d.set', step);
fprintf('RESULT %s step %d class in memory: data %s, icaact %s\n', sub, step, class(EEG.data), class(EEG.icaact));
pop_saveset(EEG, 'filename', name, 'filepath', T, 'savemode', 'twofiles');
if reload, EEG = pop_loadset('filename', name, 'filepath', T); end
end
