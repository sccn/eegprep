% DRAW_GEOMETRY - draw one recorded dialog geometry with EEGLAB's INPUTGUI and
%                 SUPERGUI, with no data, then save the window as an image
%                 and the pixel position of every control.
%
% Usage:
%   >> draw_geometry(casefile, outprefix);
%
% Inputs:
%   casefile  - JSON file written by RECORD_GEOMETRY (geometry and uilist)
%   outprefix - output path without extension: writes <outprefix>.png and
%               <outprefix>.json
%
% EEGLAB must be on the path (only guifunc and icadefs are used).

function draw_geometry(casefile, outprefix)

rec      = jsondecode(fileread(casefile));
geometry = rows_of(rec.geometry);
uilist   = cellfun(@uicontrol_arguments, cell_of(rec.uilist), 'UniformOutput', false);
args     = { 'geometry', geometry, 'uilist', uilist(:)', 'title', rec.title, 'mode', 'plot' };
if rec.helpcom,            args = [ args { 'helpcom', 'disp(''help'');' } ]; end
if ~isempty(rec.geomvert), args = [ args { 'geomvert', rec.geomvert(:)' } ]; end
options = fieldnames(rec.options);
for iOpt = 1:length(options)
    args = [ args { options{iOpt}, rec.options.(options{iOpt}) } ]; %#ok<AGROW>
end

inputgui(args{:});
fig = gcf;
drawnow; pause(1); drawnow;

% positions in pixels from the bottom left of the figure, as MATLAB reports them
% ----------------------------------------------------------------------------
allobj   = findobj('parent', fig, 'type', 'uicontrol');
allobj   = allobj(end:-1:1);
controls = cell(1, length(allobj));
for iObj = 1:length(allobj)
    h = allobj(iObj);
    set(h, 'units', 'pixels');
    controls{iObj} = struct('style', get(h, 'style'), 'string', {get(h, 'string')}, 'tag', get(h, 'tag'), ...
        'position', get(h, 'position'), 'extent', get(h, 'extent'), 'visible', char(get(h, 'visible')), ...
        'fontname', get(h, 'fontname'), 'fontsize', get(h, 'fontsize'), ...
        'horizontalalignment', get(h, 'horizontalalignment'));
    set(h, 'units', 'normalized');
end
figpos = get(fig, 'position');
out = struct('name', rec.name, 'matlab', version, 'computer', computer, ...
    'figure', struct('width', figpos(3), 'height', figpos(4)), 'controls', {controls});
fid = fopen([ outprefix '.json' ], 'w');
fprintf(fid, '%s\n', jsonencode(out, 'PrettyPrint', true));
fclose(fid);

frame = getframe(fig);
imwrite(frame.cdata, [ outprefix '.png' ]);
close(fig);

% jsondecode returns a matrix when all rows have the same length
% ---------------------------------------------------------------
function rows = rows_of(value)
if isnumeric(value)
    rows = num2cell(value, 2)';
else
    rows = cellfun(@(row) row(:)', value(:)', 'UniformOutput', false);
end

function list = cell_of(value)
if iscell(value), list = value; else, list = num2cell(value); end

% one uilist entry: { 'style' 'text' 'string' 'abc' ... } or {} for an empty cell
% --------------------------------------------------------------------------------
function entry = uicontrol_arguments(entry)
if isempty(entry), entry = {}; return; end
entry = entry(:)';
for iProp = 2:2:length(entry)
    if iscell(entry{iProp}), entry{iProp} = entry{iProp}(:)'; end
    if isnumeric(entry{iProp}), entry{iProp} = entry{iProp}(:)'; end
end
