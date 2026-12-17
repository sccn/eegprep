% Issue 1179, December 17, 2026: step 5 of the harness (ICLabel, flag, component removal) in an EEGLAB session that
% holds double precision data and activations (option_single = 0), from the reference step 4 files.
% In the reference session option_single is 1: eeg_checkset then holds EEG.icaact as single, and pop_subcomp line 175
% multiplies icawinv by those single activations, so the back projection is computed in single precision.
E = '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/eeglab'; R = '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat';
T = '/mnt/v1/arno/parity_ica/fix1179/dec17/subcomp_double';
if ~exist(T, 'dir'), mkdir(T); end
addpath(E); eeglab('nogui');
eeglab_options; fprintf('RESULT option_single %d\n', option_single);
subs = strsplit(getenv('SUBS'), ' ');
for k = 1:numel(subs)
    sub = subs{k};
    EEG = pop_loadset('filename', [sub '_run-1_step4.set'], 'filepath', R);
    c0 = class(EEG.data); a0 = class(EEG.icaact);
    EEG = iclabel(EEG);
    EEG = pop_icflag(EEG, [NaN NaN; 0.9 1; 0.9 1; NaN NaN; NaN NaN; NaN NaN; NaN NaN]);
    rej = find(EEG.reject.gcompreject);
    if ~isempty(rej), EEG = pop_subcomp(EEG, rej, 0); end
    fprintf('RESULT %s data %s, activations %s, rejected %s, output %s\n', sub, c0, a0, mat2str(rej(:)'), class(EEG.data));
    pop_saveset(EEG, 'filename', [sub '_run-1_step5.set'], 'filepath', T, 'savemode', 'twofiles');
end
fprintf('RESULT DONE\n');
