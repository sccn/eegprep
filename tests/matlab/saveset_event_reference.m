function saveset_event_reference(folder, cond, mixed, extra, check, version, fails)
EEG = eeg_emptyset;
EEG.data = zeros(2, 100, 'single');
EEG.nbchan = 2;
EEG.pnts = 100;
EEG.trials = 1;
EEG.srate = 100;
EEG.xmax = 0.99;
types = {'s', 's', 's'};
if mixed, types = {1, 'boundaryx', 3}; end
for i = 1:3
    EEG.event(i).type = types{i};
    EEG.event(i).latency = 10*i;
    EEG.event(i).cond = cond{i};
    if extra, EEG.event(i).vector = 1:3; end
end
EEG.urevent = EEG.event;
for i = 1:3, EEG.event(i).urevent = i; end
args = {};
if ~isempty(check), args = {'check', check}; end
try
    pop_saveset(EEG, 'filename', 'reference.set', 'filepath', folder, 'version', version, args{:});
catch err
    if fails && contains(err.message, 'Input to num2str must be numeric'), return; end
    rethrow(err)
end
assert(~fails, 'EEGLAB accepted a cell in a mixed field')
ref = load('-mat', fullfile(folder, 'reference.set'));
py = load('-mat', fullfile(folder, 'python.set'));
for table = {'event', 'urevent'}
    expected = ref.(table{1});
    actual = py.(table{1});
    assert(numel(actual) == numel(expected))
    for field = fieldnames(expected)'
        for i = 1:numel(expected)
            a = actual(i).(field{1});
            b = expected(i).(field{1});
            assert(strcmp(class(a), class(b)) && isequaln(a, b), ...
                '%s(%d).%s: Python %s, MATLAB %s', table{1}, i, field{1}, class(a), class(b))
        end
    end
end
end
