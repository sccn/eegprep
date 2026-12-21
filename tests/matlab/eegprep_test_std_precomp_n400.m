function [erp, spec] = eegprep_test_std_precomp_n400(folder, removal)
% Keep the ten datasets in MATLAB and return only the two measures in dataset order.
[S, A] = pop_loadstudy('filename', 'n400clustedit.study', 'filepath', folder);
S = std_selectdesign(S, A, 1);
opts = {'rmclust', 3};
if strcmp(removal, 'rmicacomps')
    for k = 1:numel(A)
        A(k).reject.gcompreject(1:2) = true;
    end
    opts = {'rmicacomps', 'on'};
end
[S, A] = std_precomp(S, A, {}, 'erp', 'on', 'spec', 'on', 'specparams', {'specmode', 'fft'}, ...
    'recompute', 'on', 'interp', 'on', opts{:});
labels = {A(1).chanlocs.labels};
[~, erps] = std_readdata(S, A, 'channels', labels, 'datatype', 'erp');
[~, spectra] = std_readdata(S, A, 'channels', labels, 'datatype', 'spec');
for k = 1:numel(S.datasetinfo)
    info = S.datasetinfo(k);
    condition = strcmp(info.condition, S.design(1).variable(1).value);
    subject = strcmp(info.subject, S.design(1).cases.value);
    erp(:, :, info.index) = erps{condition}(:, :, subject);
    spec(:, :, info.index) = spectra{condition}(:, :, subject);
end
end
