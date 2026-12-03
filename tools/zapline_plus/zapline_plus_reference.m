% ZAPLINE_PLUS_REFERENCE - Write MATLAB Zapline-plus outputs for EEGPrep's parity test.
%
% Needs MATLAB with the Signal Processing and Statistics toolboxes, and the
% Zapline-plus plugin (https://github.com/MariusKlug/zapline-plus) on the path.
%
%   1. In the EEGPrep checkout:  uv run python -m tools.zapline_plus.parity_cases
%   2. In MATLAB:                zapline_plus_reference('tests/parity_expected/zapline_plus')
%   3. In the EEGPrep checkout:  uv run python -m tools.zapline_plus.parity_cases summarize
%      (writes tests/parity_expected/zapline_plus.json, which is committed)
%   4. In the EEGPrep checkout:  uv run pytest tests/test_zapline_plus_parity.py
%
% Each <case>_input.mat holds data (channels x samples, double), srate and
% options_json; this writes <case>_matlab.mat with cleanData, noisefreqs,
% the analyticsResults struct, and the plugin file, its SHA-256 and the MATLAB version.

function zapline_plus_reference(folder)

files = dir(fullfile(folder, '*_input.mat'));
if isempty(files)
    error('No *_input.mat in %s; run tools.zapline_plus.parity_cases first.', folder);
end
pluginFile = which('clean_data_with_zapline_plus');
if isempty(pluginFile)
    error('clean_data_with_zapline_plus is not on the MATLAB path.');
end
pluginSha256 = sha256_of_file(pluginFile);
matlabVersion = version;
for k = 1:numel(files)
    in = load(fullfile(folder, files(k).name));
    options = jsondecode(in.options_json);
    if isempty(options)
        options = struct();
    end
    options.plotResults = 0;
    [cleanData, config, analytics] = clean_data_with_zapline_plus(double(in.data), double(in.srate), options);
    noisefreqs = config.noisefreqs;
    caseName = strrep(files(k).name, '_input.mat', '');
    save(fullfile(folder, [caseName '_matlab.mat']), 'cleanData', 'noisefreqs', 'analytics', ...
        'pluginFile', 'pluginSha256', 'matlabVersion', '-v7');
    fprintf('wrote %s_matlab.mat\n', caseName);
end
end

function digest = sha256_of_file(path)
fid = fopen(path, 'r');
bytes = fread(fid, inf, '*uint8');
fclose(fid);
md = java.security.MessageDigest.getInstance('SHA-256');
md.update(bytes);
digest = sprintf('%02x', typecast(md.digest(), 'uint8'));
end
