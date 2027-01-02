function [removed, interpolated, both] = eegprep_test_std_pac_rmcomps_interp(filename)
% std_pac saves and rereads its PAC file beside the dataset.
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_select(pop_loadset(filename), 'trial', 1:20);
EEG.filepath = folder;
EEG.filename = 'S01.set';
labels = {EEG.chanlocs.labels};
args = {'channels1', labels(1), 'channels2', labels(2), 'freqs', [20 40], ...
    'freqphase', 10, 'nfreqs', 4, 'timesout', -200:50:1000, 'recompute', 'on'};
removed = abs(double(squeeze(std_pac(EEG, args{:}, 'rmcomps', 1))));
interpolated = abs(double(squeeze(std_pac(EEG, args{:}, 'interp', EEG.chanlocs))));
both = abs(double(squeeze(std_pac(EEG, args{:}, 'rmcomps', 1, 'interp', EEG.chanlocs))));
end
