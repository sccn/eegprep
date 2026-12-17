% A real EEGLAB session with option_single = 1: every function receives the data as pop_loadset returns them (single).
% Same calls, same save and reload between steps as run_pipeline_eeglabcompat.py. Compared at each step with the
% December 10 reference, where the MATLAB bridge of EEGPrep hands double data to every function.
E = '/mnt/v1/arno/parity_ica/fix1179/eeglab_single'; R = '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat';
sub = getenv('SUB'); T = ['/mnt/v1/arno/parity_ica/fix1179/mat_session/' sub];
if ~exist(T, 'dir'), mkdir(T); end
addpath(E); eeglab('nogui'); addpath(genpath([E '/plugins/picard']));
eeglab_options; fprintf('RESULT %s option_single in this session: %d, threads %d\n', sub, option_single, maxNumCompThreads);
full = pop_loadset('filename', [sub '_run-1_step2.set'], 'filepath', R);
EEG = full; fprintf('RESULT %s class after loading: %s\n', sub, class(EEG.data));
EEG = clean_artifacts(EEG, 'FlatlineCriterion', 5, 'ChannelCriterion', 0.8, 'LineNoiseCriterion', 4, 'Highpass', [0.25 0.75], ...
    'BurstCriterion', 20, 'WindowCriterion', 0.25, 'BurstRejection', 'on', 'Distance', 'Euclidian', 'WindowCriterionTolerances', [-Inf 7]);
EEG = keep(EEG, T, 3); show(sub, 3, 'cleaning', EEG, R);
EEG = eeg_picard(EEG);
EEG = keep(EEG, T, 4);
ref = pop_loadset('filename', [sub '_run-1_step4.set'], 'filepath', R, 'loadmode', 'info');
um = double(ref.icaweights) * double(ref.icasphere); u = double(EEG.icaweights) * double(EEG.icasphere); m = double(EEG.icawinv);
fprintf('RESULT %s step 4 ICA, same order and sign assumed: unmixing %.3e, mixing %.3e\n', sub, norm(u-um,'fro')/norm(um,'fro'), ...
    norm(m-double(ref.icawinv),'fro')/norm(double(ref.icawinv),'fro'));
EEG = iclabel(EEG);
probs = EEG.etc.ic_classification.ICLabel.classifications;
EEG = pop_icflag(EEG, [NaN NaN; 0.9 1; 0.9 1; NaN NaN; NaN NaN; NaN NaN; NaN NaN]);
rej = find(EEG.reject.gcompreject);
fprintf('RESULT %s rejected components: %s\n', sub, mat2str(rej(:)'));
if ~isempty(rej), EEG = pop_subcomp(EEG, rej, 0); end
fprintf('RESULT %s class after component removal, before saving: %s\n', sub, class(EEG.data));
EEG = keep(EEG, T, 5); show(sub, 5, 'component removal', EEG, R);
EEG = eeg_interp(EEG, full.chanlocs, 'spherical');
EEG = keep(EEG, T, 6); show(sub, 6, 'interpolation', EEG, R);
EEG = pop_epoch(EEG, {'standard', 'oddball', 'oddball_with_reponse'}, [-0.5 1.0]);
EEG = pop_rmbase(EEG, [-500 0]);
fprintf('RESULT %s class after baseline removal, before saving: %s\n', sub, class(EEG.data));
EEG = keep(EEG, T, 7); show(sub, 7, 'epochs and baseline', EEG, R);
save(fullfile(T, 'ica.mat'), 'probs', 'u', 'm', '-v7');
fprintf('RESULT %s DONE\n', sub);
function EEG = keep(EEG, T, step)
name = sprintf('step%d.set', step);
pop_saveset(EEG, 'filename', name, 'filepath', T, 'savemode', 'twofiles');
EEG = pop_loadset('filename', name, 'filepath', T);
end
function show(sub, step, name, EEG, R)
ref = pop_loadset('filename', sprintf('%s_run-1_step%d.set', sub, step), 'filepath', R);
a = single(EEG.data); b = single(ref.data);
if ~isequal(size(a), size(b)), fprintf('RESULT %s step %d %s: class %s, sizes differ\n', sub, step, name, class(EEG.data)); return; end
d = abs(ordered(a) - ordered(b));
fprintf('RESULT %s step %d %s: class %s, %d of %d samples differ, %d over one float32 step, largest %d steps, %.2e uV\n', sub, step, name, class(EEG.data), nnz(d), numel(d), nnz(d > 1), max(d), max(abs(double(a(:)) - double(b(:)))));
end
function o = ordered(x)
u = int64(typecast(single(x(:)), 'uint32'));
o = u; neg = u >= 2^31; o(neg) = -(u(neg) - 2^31);
end
