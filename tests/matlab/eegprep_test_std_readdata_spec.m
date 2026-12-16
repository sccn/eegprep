function [spectra, freqs] = eegprep_test_std_readdata_spec(filename, varargin)
% Channel spectra of a one-dataset STUDY (frequencies x channels) from std_precomp then std_readdata.
% varargin holds the 'specparams' of std_precomp. The dataset is saved in a temporary
% folder first, because std_precomp writes its measure file next to the dataset.
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
EEG = pop_saveset(EEG, 'filename', 'S01.set', 'filepath', folder);
[STUDY, ALLEEG] = std_editset([], EEG, 'name', 'spec', 'updatedat', 'off', ...
    'commands', { { 'index', 1, 'subject', 'S01' } });
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, {}, 'spec', 'on', 'recompute', 'on', 'specparams', varargin);
[~, spectra, freqs] = std_readdata(STUDY, ALLEEG, 'channels', { ALLEEG(1).chanlocs.labels }, 'datatype', 'spec');
spectra = double(spectra{1});
freqs = double(freqs);
end
