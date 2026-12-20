function [spectra, freqs] = eegprep_test_std_spec_fft(filename, logtrials)
% Single-trial 'fft' spectra of every channel from std_spec (channels x frequencies x trials).
EEG = pop_loadset(filename);
EEG.data = double(EEG.data);
[spectra, freqs] = std_spec(EEG, 'channels', { EEG.chanlocs.labels }, 'specmode', 'fft', ...
    'logtrials', logtrials, 'savefile', 'off', 'recompute', 'on');
spectra = double(spectra);
end
