function std_plottf_maskdata_reference(eeglab_root, output_file)
% STUDY image values and masks from EEGLAB fa04ed5e585f848e818a349c29d9fd87b9479bbe.
% The pinned EEGLAB predates the subject and group masking fix in PR 1267.
addpath(eeglab_root);
eeglab('nogui');
assert(strcmp(which('std_plottf'), fullfile(eeglab_root, 'functions', 'studyfunc', 'std_plottf.m')));
set(groot, 'defaultFigureVisible', 'off');

out.times = -200:100:700;
out.freqs = 4:4:24;
[f, t, s] = ndgrid(1:6, 1:10, -1:1);
for c = 0:1
    for g = 0:1
        % Overlapping effects distinguish the pooled and within-cell contrasts.
        values = sin(f + t/2) + 2.5*c*(f <= 3) + 2.5*g*(t >= 5) ...
            - 2.4*c*g*(f+t > 9) + s*(0.8 + 0.4*c);
        out.ersp{c+1,g+1} = values;
        out.itc{c+1,g+1} = (values + 3)/10;
    end
end

out.ersp_group = capture(out, 'ersp', 'off', 'on', 'marginal', 0.05, [-6 6]);
out.ersp_group_main = capture(out, 'ersp', 'off', 'on', 'main', 0.05, []);
out.ersp_condition = capture(out, 'ersp', 'on', 'off', 'marginal', 0.05, []);
out.ersp_condition_main = capture(out, 'ersp', 'on', 'off', 'main', 0.05, []);
out.ersp_empty = capture(out, 'ersp', 'off', 'on', 'marginal', 1e-12, []);
out.itc_group = capture(out, 'itc', 'off', 'on', 'marginal', 0.05, [0 1]);
out.itc_condition = capture(out, 'itc', 'on', 'off', 'marginal', 0.05, []);
out.ersp_both = capture(out, 'ersp', 'on', 'on', 'main', 0.05, [-6 6]);
out.ersp_rms = capture(out, 'ersp', 'on', 'off', 'main', 0.05, [], 'rms');
% Component clusters hold frequency x time x components. std_plottf averages them before masking.
out.ersp_component = capture(out, 'ersp', 'on', 'off', 'main', 0.05, [], 'component');
save(output_file, '-struct', 'out', '-v7');
end

function ref = capture(input, datatype, cond, group, effect, alpha, limits, average)
if nargin < 8, average = 'ave'; end
data = input.(datatype);
stats = pop_statparams([], 'condstats', cond, 'groupstats', group, 'effect', effect, 'method', 'param');
stats.paired = {'on', 'off'};
[pc, pg, pi] = std_stat(data, stats);
p = cat(3, pc{:}, pg{:}, pi{:});
assert(all(abs(p(:) - alpha) > 1e-3), 'Unstable threshold');
stats.eeglab.alpha = alpha;
[ref.condmask, ref.groupmask, ref.intermask] = std_stat(data, stats);
if alpha == 1e-12
    assert(~any(cat(3, ref.groupmask{:}), 'all'));
elseif ~strcmp(cond, group)
    if strcmp(cond, 'on')
        marginal = ref.condmask;
        main = ref.intermask{1};
    else
        marginal = ref.groupmask;
        main = ref.intermask{2};
    end
    assert(all(cellfun(@(m) ~isequal(m, main), marginal)));
    masks = cat(3, marginal{:});
    assert(any(main(:)) && ~all(main(:)) && any(masks(:)) && ~all(masks(:)));
end

titles = {'C1 G1', 'C1 G2'; 'C2 G1', 'C2 G2'};
cells = data;
if strcmp(average, 'component')
    average = 'rms';
else
    cells = cellfun(@(x) reshape(x, 6, 10, 1, 3), data, 'UniformOutput', false);
end
std_plottf(input.times, input.freqs, cells, 'titles', titles, 'plottopo', 'off', ...
    'threshold', alpha, 'effect', effect, 'maskdata', 'on', 'averagemode', average, ...
    'datatype', datatype, 'caxis', limits, 'condstats', ref.condmask, ...
    'groupstats', ref.groupmask, 'interstats', ref.intermask);
found = false(2, 2);
for im = findobj(gcf, 'Type', 'image')'
    if ~isequal(size(im.CData), [6 10]), continue; end
    ax = ancestor(im, 'axes');
    [c, g] = find(strcmp(titles, ax.Title.String));
    assert(isscalar(c) && ~found(c,g), 'Unexpected panel title');
    found(c,g) = true;
    ref.images{c,g} = im.CData;
    ref.clim{c,g} = ax.CLim;
end
assert(all(found(:)), 'Missing STUDY panel');
close(gcf);
end
