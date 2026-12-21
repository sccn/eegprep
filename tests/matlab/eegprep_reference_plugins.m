function eegprep_reference_plugins(eeglab_root)
% Put optional plugin functions on the path. eeglab('nogui') adds each plugin
% folder but does not run eegplugin_* hooks, which is where JSONio and Biosig
% add their nested folders.
jsonio = fullfile(eeglab_root, 'plugins', 'EEG-BIDS', 'JSONio');
if exist(fullfile(jsonio, 'jsonread.m'), 'file')
    addpath(jsonio);
end
biosig = dir(fullfile(eeglab_root, 'plugins', 'Biosig*', 'biosig', 't200_FileAccess', 'sopen.m'));
for index = 1:numel(biosig)
    addpath(biosig(index).folder);
end
% eeglab('nogui') does not run eegplugin_dipfit, so standard_1005.elc stays
% off the path and bids_chan_lookup drops the imported dataset.
if ~exist('standard_mri.mat', 'file')
    dipfitp = fileparts(which('dipfitdefs.m'));
    if ~isempty(dipfitp)
        addpath(fullfile(dipfitp, 'standard_BEM'));
        addpath(fullfile(dipfitp, 'standard_BEM', 'elec'));
        addpath(fullfile(dipfitp, 'standard_BEM', 'skin'));
        addpath(fullfile(dipfitp, 'standard_BESA'));
    end
end
if ~isempty(which('pop_read_erpss'))
    setup_erpss();
end
if isempty(which('openbdf'))
    setup_bdf(fullfile(eeglab_root, 'plugins'));
end
end

function setup_erpss()
% A prebuilt MEX may exist but fail to load on this host.
try
    sample = decompresserpss(uint8([0 224]'), 1, 1, 0);
    if sample == 0
        return
    end
catch
    % Fall through to a native build.
end
% The .cc file is C and uses the original separate-complex MEX API.
mex_dir = tempname;
mkdir(mex_dir);
c_file = fullfile(mex_dir, 'decompresserpss.c');
copyfile(fullfile(fileparts(which('pop_read_erpss')), 'decompresserpss.cc'), c_file);
mex('-silent', '-R2017b', '-outdir', mex_dir, c_file);
addpath(mex_dir, '-begin');
end

function setup_bdf(plugins)
% Keep the rest of the plugin's private functions off the MATLAB path.
sources = [dir(fullfile(plugins, 'Fileio*', 'private', 'openbdf.m')); ...
           dir(fullfile(plugins, '*ieldtrip*', 'fileio', 'private', 'openbdf.m'))];
files = {'openbdf.m', 'readbdf.m', 'fopen_or_error.m'};
for index = 1:numel(sources)
    folder = sources(index).folder;
    if ~all(isfile(fullfile(folder, files)))
        continue
    end
    bdf_dir = tempname;
    mkdir(bdf_dir);
    for file = files
        copyfile(fullfile(folder, file{1}), bdf_dir);
    end
    if isempty(which('ft_error'))
        utilities = dir(fullfile(plugins, '*ieldtrip*', 'utilities', 'ft_error.m'));
        if ~isempty(utilities)
            addpath(utilities(1).folder);
        else
            % Fileio keeps ft_error and its dependencies private too.
            private_dir = fullfile(bdf_dir, 'private');
            mkdir(private_dir);
            for file = {'ft_error.m', 'ft_notification.m', 'ft_version.m', 'defaultId.m'}
                copyfile(fullfile(folder, file{1}), private_dir);
            end
        end
    end
    addpath(bdf_dir, '-begin');
    return
end
end
