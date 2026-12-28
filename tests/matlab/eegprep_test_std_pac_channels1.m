function reference = eegprep_test_std_pac_channels1(filename)
EEG = pop_select(pop_loadset(filename), 'trial', 1:20);
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG.filepath = folder;
EEG.filename = 'S01.set';
X = std_pac(EEG, 'channels1', {'F3'}, 'freqs', [20 40], 'freqphase', 10, ...
    'nfreqs', 4, 'timesout', -200:50:1000, 'recompute', 'on');
reference = abs(double(squeeze(X)));
end
