function edf_bdf_reader_compare(manifest, outdir)
% EDF_BDF_READER_COMPARE - EEGLAB reference for tools/edf_bdf_reader_compare.py.
%
% Reads every file of a manifest (one "id<TAB>path" line per file) with
% EEGLAB's pop_biosig(file) and saves ml_<id>.mat in outdir: the data, the
% sampling rate, the channel labels and the events, or the error message.
%
% Usage (EEGLAB on the MATLAB path):
%   matlab -batch "edf_bdf_reader_compare('manifest.tsv', 'out')"
if ~exist('pop_biosig', 'file'), eeglab nogui; end
lines = strsplit(strtrim(fileread(manifest)), newline);
for iLine = 1:numel(lines)
    parts = strsplit(lines{iLine}, char(9));
    res = struct('id', parts{1}, 'file', parts{2}, 'error', '');
    try
        tic;
        EEG = pop_biosig(parts{2});
        res.seconds = toc;
        res.data = EEG.data;
        res.srate = EEG.srate;
        res.pnts = EEG.pnts;
        res.trials = EEG.trials;
        res.labels = {EEG.chanlocs.labels};
        if isempty(res.labels), res.labels = {}; end
        res.types = {};
        res.latencies = [];
        res.durations = [];
        for iEvent = 1:numel(EEG.event)
            type = EEG.event(iEvent).type;
            if isnumeric(type), type = num2str(type); end
            res.types{end+1} = type;
            res.latencies(end+1) = EEG.event(iEvent).latency;
            if isfield(EEG.event, 'duration') && ~isempty(EEG.event(iEvent).duration)
                res.durations(end+1) = EEG.event(iEvent).duration;
            else
                res.durations(end+1) = NaN;
            end
        end
    catch err
        res.error = err.message;
    end
    fprintf('%s %s %s\n', res.id, parts{2}, res.error);
    save(fullfile(outdir, ['ml_' res.id '.mat']), '-struct', 'res', '-v7');
end
end
