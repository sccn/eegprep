% Issue 1179, December 17, 2026: steps 4 to 7 of the parity harness in MATLAB, with the stopping rule of Picard as the only change.
% Each function receives the data as double, as the MATLAB bridge of EEGPrep hands them (eeglabcompat.py, matlab_restore_input),
% and each step is saved as two files and reloaded, as run_pipeline_eeglabcompat.py does. Input: the reference step 3 file.
% TOLS = 0 runs eeg_picard(EEG) with its defaults (tol 1e-7, 512 iterations): the control, which must give the reference files.
E = '/mnt/v1/arno/parity_ica/fix1179/eeglab_single'; R = '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat';
sub = getenv('SUB'); tols = str2num(getenv('TOLS')); maxit = str2double(getenv('MAXIT')); %#ok<ST2NM>
addpath(E); eeglab('nogui'); addpath(genpath([E '/plugins/picard']));
eeglab_options; fprintf('RESULT %s option_single %d, threads %d\n', sub, option_single, maxNumCompThreads);
full = pop_loadset('filename', [sub '_run-1_step2.set'], 'filepath', R);
for tol = tols
    T = sprintf('/mnt/v1/arno/parity_ica/fix1179/dec17/tight/matlab/tol%g', tol);
    if ~exist(T, 'dir'), mkdir(T); end
    EEG = pop_loadset('filename', [sub '_run-1_step3.set'], 'filepath', R);
    EEG.data = double(EEG.data);
    fprintf('RESULT %s tol %g PICARD START\n', sub, tol); t0 = tic;
    if tol == 0, EEG = eeg_picard(EEG); else, EEG = eeg_picard(EEG, 'tol', tol, 'max_iter', maxit); end
    fprintf('RESULT %s tol %g PICARD END %.1f s\n', sub, tol, toc(t0));
    EEG = keep(EEG, T, sub, 4);
    u = double(EEG.icaweights) * double(EEG.icasphere); m = double(EEG.icawinv);
    EEG.data = double(EEG.data);
    EEG = iclabel(EEG);
    probs = EEG.etc.ic_classification.ICLabel.classifications;
    EEG.data = double(EEG.data);
    EEG = pop_icflag(EEG, [NaN NaN; 0.9 1; 0.9 1; NaN NaN; NaN NaN; NaN NaN; NaN NaN]);
    rej = find(EEG.reject.gcompreject);
    fprintf('RESULT %s tol %g rejected components: %s\n', sub, tol, mat2str(rej(:)'));
    EEG.data = double(EEG.data);
    if ~isempty(rej), EEG = pop_subcomp(EEG, rej, 0); end
    EEG = keep(EEG, T, sub, 5);
    EEG.data = double(EEG.data);
    EEG = eeg_interp(EEG, full.chanlocs, 'spherical');
    EEG = keep(EEG, T, sub, 6);
    EEG.data = double(EEG.data);
    EEG = pop_epoch(EEG, {'standard', 'oddball', 'oddball_with_reponse'}, [-0.5 1.0]);
    EEG.data = double(EEG.data);
    EEG = pop_rmbase(EEG, [-500 0]);
    keep(EEG, T, sub, 7);
    save(fullfile(T, [sub '_ica.mat']), 'probs', 'u', 'm', 'rej', '-v7');
    fprintf('RESULT %s tol %g DONE\n', sub, tol);
end
function EEG = keep(EEG, T, sub, step)
name = sprintf('%s_run-1_step%d.set', sub, step);
pop_saveset(EEG, 'filename', name, 'filepath', T, 'savemode', 'twofiles');
EEG = pop_loadset('filename', name, 'filepath', T);
end
