% Pull request 1208 and EEGLAB issue 1039, December 17, 2026: steps 6 and 7 of the chain in a real EEGLAB session with
% option_single = 1, starting from the step 5 file of the December 10 reference. VARIANT=today uses eeg_interp.m of
% EEGLAB develop (115e63f5d). VARIANT=fix puts a local copy first on the path, with double() on the data given to the
% interpolation (interp_fix/eeg_interp.m). Nothing is written to an option file.
variant = getenv('VARIANT'); subs = strsplit(strtrim(getenv('SUBS')));
E = '/mnt/v1/arno/parity_ica/fix1179/eeglab_single'; R = '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat';
D = '/mnt/v1/arno/parity_ica/fix1179/dbl';
addpath(E); eeglab('nogui');
if strcmp(variant, 'fix'), addpath([D '/interp_fix']); end
eeglab_options; fprintf('RESULT %s option_single %d, eeg_interp is %s\n', variant, option_single, which('eeg_interp'));
if option_single ~= 1, error('option_single is %d, wanted 1', option_single); end
for s = subs
    sub = s{1}; T = [D '/mat_' variant '/' sub];
    if ~exist(T, 'dir'), mkdir(T); end
    full = pop_loadset('filename', [sub '_run-1_step2.set'], 'filepath', R, 'loadmode', 'info');
    EEG = pop_loadset('filename', [sub '_run-1_step5.set'], 'filepath', R);
    fprintf('RESULT %s class of step 5 after loading: %s\n', sub, class(EEG.data));
    EEG = eeg_interp(EEG, full.chanlocs, 'spherical');
    fprintf('RESULT %s class after eeg_interp: %s, %d channels\n', sub, class(EEG.data), EEG.nbchan);
    EEG = keep(EEG, T, 6);
    EEG = pop_epoch(EEG, {'standard', 'oddball', 'oddball_with_reponse'}, [-0.5 1.0]);
    EEG = pop_rmbase(EEG, [-500 0]);
    EEG = keep(EEG, T, 7);
    fprintf('RESULT %s DONE\n', sub);
end
fprintf('RESULT %s ALL DONE\n', variant);
function EEG = keep(EEG, T, step)
name = sprintf('step%d.set', step);
pop_saveset(EEG, 'filename', name, 'filepath', T, 'savemode', 'twofiles');
EEG = pop_loadset('filename', name, 'filepath', T);
end
