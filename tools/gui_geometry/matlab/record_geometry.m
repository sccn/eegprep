% RECORD_GEOMETRY - record the geometry and uicontrol list that EEGLAB pop
%                   functions pass to INPUTGUI, one JSON file per function.
%
% Usage:
%   >> record_geometry(eeglabroot, outdir);
%
% Inputs:
%   eeglabroot - EEGLAB checkout (the sccn/eeglab develop branch)
%   outdir     - folder that receives <function>.json
%
% The pop functions run on EEGLAB's sample dataset with a stand-in INPUTGUI
% (matlab/record/inputgui.m), so no window opens. Callbacks and userdata are
% dropped: a recorded case draws without data.

function record_geometry(eeglabroot, outdir)

here = fileparts(mfilename('fullpath'));
addpath(eeglabroot);
evalc('eeglab(''nogui'')');
addpath(fullfile(here, 'record'), '-begin');

[~, commit] = system(sprintf('git -C "%s" rev-parse HEAD', eeglabroot));
EEG = pop_loadset(fullfile(eeglabroot, 'sample_data', 'eeglab_data_epochs_ica.set'));
EEGcont = pop_loadset(fullfile(eeglabroot, 'sample_data', 'eeglab_data.set'));
EEG.dipfit = struct('hdmfile', 'standard_vol.mat', 'coordformat', 'MNI');

cases = { ...
    'pop_rejchan'  'functions/popfunc/pop_rejchan.m'  @() pop_rejchan(EEG); ...
    'pop_rejchan.continuous'  'functions/popfunc/pop_rejchan.m'  @() pop_rejchan(EEGcont); ...
    'pop_epoch'  'functions/popfunc/pop_epoch.m'  @() pop_epoch(EEG); ...
    'pop_epoch.continuous'  'functions/popfunc/pop_epoch.m'  @() pop_epoch(EEGcont); ...
    'tf_cycle_calc'  'functions/timefreqfunc/tf_cycle_calc.m'  @() tf_cycle_calc(); ...
    'pop_resample'           'functions/popfunc/pop_resample.m'           @() pop_resample(EEG); ...
    'pop_rmbase'             'functions/popfunc/pop_rmbase.m'             @() pop_rmbase(EEG); ...
    'pop_reref'              'functions/popfunc/pop_reref.m'              @() pop_reref(EEG); ...
    'pop_autorej'            'functions/popfunc/pop_autorej.m'            @() pop_autorej(EEG); ...
    'pop_eegthresh'          'functions/popfunc/pop_eegthresh.m'          @() pop_eegthresh(EEG, 1); ...
    'pop_rejspec'            'functions/popfunc/pop_rejspec.m'            @() pop_rejspec(EEG, 1); ...
    'pop_plottopo'           'functions/popfunc/pop_plottopo.m'           @() pop_plottopo(EEG); ...
    'pop_rejkurt'  'functions/popfunc/pop_rejkurt.m'  @() pop_rejkurt(EEG, 1); ...
    'pop_rejkurt.ica'  'functions/popfunc/pop_rejkurt.m'  @() pop_rejkurt(EEG, 0); ...
    'pop_jointprob'  'functions/popfunc/pop_jointprob.m'  @() pop_jointprob(EEG, 1); ...
    'pop_jointprob.ica'  'functions/popfunc/pop_jointprob.m'  @() pop_jointprob(EEG, 0); ...
    'pop_rejtrend'  'functions/popfunc/pop_rejtrend.m'  @() pop_rejtrend(EEG, 1); ...
    'pop_rejtrend.ica'  'functions/popfunc/pop_rejtrend.m'  @() pop_rejtrend(EEG, 0); ...
    'pop_eegfilt'  'functions/popfunc/pop_eegfilt.m'  @() pop_eegfilt(EEG); ...
    'pop_eegfilt.continuous'  'functions/popfunc/pop_eegfilt.m'  @() pop_eegfilt(EEGcont); ...
    'pop_eegfiltnew'  'plugins/firfilt/pop_eegfiltnew.m'  @() pop_eegfiltnew(EEG); ...
    'pop_eegfiltnew.continuous'  'plugins/firfilt/pop_eegfiltnew.m'  @() pop_eegfiltnew(EEGcont); ...
    'pop_firma'  'plugins/firfilt/pop_firma.m'  @() pop_firma(EEG); ...
    'pop_firma.continuous'  'plugins/firfilt/pop_firma.m'  @() pop_firma(EEGcont); ...
    'pop_firpm'  'plugins/firfilt/pop_firpm.m'  @() pop_firpm(EEG); ...
    'pop_firpm.continuous'  'plugins/firfilt/pop_firpm.m'  @() pop_firpm(EEGcont); ...
    'pop_firpmord'  'plugins/firfilt/pop_firpmord.m'  @() pop_firpmord([0.76 0.84], [1 0]); ...
    'pop_firwsord'  'plugins/firfilt/pop_firwsord.m'  @() pop_firwsord(); ...
    'pop_kaiserbeta'  'plugins/firfilt/pop_kaiserbeta.m'  @() pop_kaiserbeta(); ...
    'pop_firws'              'plugins/firfilt/pop_firws.m'                @() pop_firws(EEG); ...
    'pop_dipfit_gridsearch'  'plugins/dipfit/pop_dipfit_gridsearch.m'     @() pop_dipfit_gridsearch(EEG); ...
    'pop_iclabel'            'plugins/ICLabel/pop_iclabel.m'              @() pop_iclabel(EEG); ...
    'pop_select'             'functions/popfunc/pop_select.m'             @() pop_select(EEG); ...
    'pop_editeventfield'     'functions/popfunc/pop_editeventfield.m'     @() pop_editeventfield(EEG); ...
    'pop_selectevent'        'functions/popfunc/pop_selectevent.m'        @() pop_selectevent(EEG); ...
    'pop_chanedit'           'functions/popfunc/pop_chanedit.m'           @() pop_chanedit(EEG) };

for iCase = 1:size(cases, 1)
    setappdata(0, 'gui_geometry_record', []);
    try
        evalc('cases{iCase, 3}()');
    catch err
        if ~strcmp(err.identifier, 'gui_geometry:recorded'), rethrow(err); end
    end
    args = getappdata(0, 'gui_geometry_record');
    if isempty(args), error('%s did not call inputgui', cases{iCase, 1}); end
    rec = named_arguments(args);
    rec.name          = cases{iCase, 1};
    rec.source        = cases{iCase, 2};
    rec.eeglab_commit = strtrim(commit);
    fid = fopen(fullfile(outdir, [ cases{iCase, 1} '.json' ]), 'w');
    fprintf(fid, '%s\n', jsonencode(rec, 'PrettyPrint', true));
    fclose(fid);
    fprintf('%s: %d rows, %d controls\n', rec.name, length(rec.geometry), length(rec.uilist));
end

% same decoding as inputgui.m: positional arguments are
% geometry, uilist, helpcom, title, userdata, mode, geomvert
% --------------------------------------------------------
function rec = named_arguments(args)
if ~ischar(args{1})
    names = { 'geometry' 'uilist' 'helpcom' 'title' 'userdata' 'mode' 'geomvert' };
    args  = [ names(1:length(args)); args ];
    args  = args(:)';
end
rec = struct('title', '', 'geometry', {{}}, 'geomvert', [], 'helpcom', false, 'options', struct(), 'uilist', {{}});
for iArg = 1:2:length(args)
    value = args{iArg+1};
    switch lower(args{iArg})
        case 'geometry'
            if ~iscell(value), value = arrayfun(@(n) ones(1, n), value, 'UniformOutput', false); end
            rec.geometry = cellfun(@(row) num2cell(row), value, 'UniformOutput', false);
        case 'geomvert', rec.geomvert = num2cell(value(:)');
        case 'uilist',   rec.uilist = cellfun(@drawable, value, 'UniformOutput', false);
        case 'helpcom',  rec.helpcom = ~isempty(value);
        case 'title',    rec.title = value;
        case { 'userdata' 'eval' 'mode' 'getresult' }
        otherwise,       rec.options.(lower(args{iArg})) = value;
    end
end

% drop what needs data or code (callbacks, userdata) and keep the order of
% the other properties, which supergui.m reads
% -------------------------------------------------------------------------
function entry = drawable(entry)
keep = true(1, length(entry));
for iProp = 1:2:length(entry)-1
    if ischar(entry{iProp}) && any(strcmpi(entry{iProp}, { 'callback' 'userdata' 'keypressfcn' 'buttondownfcn' }))
        keep(iProp:iProp+1) = false;
    elseif ischar(entry{iProp+1}) && size(entry{iProp+1}, 1) > 1
        entry{iProp+1} = cellstr(entry{iProp+1})';
    end
end
entry = entry(keep);
