% Does MATLAB's interpolation step depend on the class of the data? sub-002, no component removed.
E = '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/eeglab'; R = '/mnt/v1/arno/parity_ica/clean53-before.xucvKTHx/run/matlab_eeglabcompat';
P = '/mnt/v1/arno/parity_ica/fix1179/develop/python_eegprep';
addpath(E); eeglab('nogui');
eeglab_options; fprintf('option_single in this session: %d\n', option_single);
for s = {'sub-002', 'sub-009'}
    sub = s{1};
    EEG = pop_loadset('filename', [sub '_run-1_step5.set'], 'filepath', R);
    full = pop_loadset('filename', [sub '_run-1_step2.set'], 'filepath', R);
    ref = pop_loadset('filename', [sub '_run-1_step6.set'], 'filepath', R); ref = single(ref.data);
    py = pop_loadset('filename', [sub '_run-1_step6.set'], 'filepath', P); py = single(py.data);
    A = EEG; A.data = single(A.data); A = eeg_interp(A, full.chanlocs, 'spherical');
    B = EEG; B.data = double(B.data); B = eeg_interp(B, full.chanlocs, 'spherical');
    fprintf('%s: class with single input %s, with double input %s\n', sub, class(A.data), class(B.data));
    show([sub ' MATLAB single input against the reference'], single(A.data), ref);
    show([sub ' MATLAB double input against the reference'], single(B.data), ref);
    show([sub ' EEGPrep develop against the reference'], py, ref);
    show([sub ' EEGPrep develop against MATLAB double input'], py, single(B.data));
end
function show(label, a, b)
if ~isequal(size(a), size(b)), fprintf('%s: sizes differ\n', label); return; end
d = abs(ordered(a) - ordered(b));
fprintf('%s: %d of %d samples differ, %d over one float32 step, largest %.2e uV\n', label, nnz(d), numel(d), nnz(d > 1), max(abs(double(a(:)) - double(b(:)))));
end
function o = ordered(x)
u = int64(typecast(single(x(:)), 'uint32'));
o = u; neg = u >= 2^31; o(neg) = -(u(neg) - 2^31);
end
