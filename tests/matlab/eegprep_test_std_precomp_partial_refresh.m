function [spectra, freqs, activations] = eegprep_test_std_precomp_partial_refresh(filename)
% S2's FPz and component spectra must survive each ERP-only call.
if nargin == 0
    filename = fullfile(pwd, 'sample_data', 'eeglab_data_epochs_ica.set');
end
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
for k = 1:2
    part = pop_select(EEG, 'trial', (1:20) + 20*(k-1), 'point', [100 164]);
    part.subject = sprintf('S%d', k);
    part.session = 1;
    part.run = k;
    D(k) = pop_saveset(part, 'filename', [part.subject '.set'], 'filepath', folder);
end
[S,D] = std_editset([], D, 'name', 'partial refresh', 'updatedat', 'off', ...
    'commands', {{'index',1,'subject','S1'}, {'index',2,'subject','S2'}});
activations = eeg_getdatact(D(2), 'component', 1:32);
opts = {'erp','on','spec','on','specparams',{'specmode','fft','logtrials','on'},'recompute','on'};
[S,D] = std_precomp(S,D,{'FPz'},opts{:});
[S,D] = std_precomp(S,D,'components','allcomps','on',opts{:});
[spectra, freqs] = read_s2(S,D);
for edit = {'remove','rename','reorder'}
    study = S;
    data = D;
    switch edit{1}
        case 'remove'
            [study,data] = std_rmdat(study,data,'datinds',1);
        case 'rename'
            data(2) = pop_saveset(data(2),'filename','renamed.set','filepath',folder);
            study.datasetinfo(2).filename = data(2).filename;
        case 'reorder'
            data = data([2 1]);
            study.datasetinfo = study.datasetinfo([2 1]);
            [study.datasetinfo.index] = deal(1,2);
    end
    study = std_checkset(study,data);
    [study,data] = std_precomp(study,data,{'FPz'},'erp','on','recompute','off');
    [study,data] = std_precomp(study,data,'components','allcomps','on','erp','on','recompute','off');
    [actual, axis] = read_s2(study,data);
    assert(isequal(actual,spectra) && isequal(axis,freqs), edit{1});
    fprintf('%s: FPz and 32 components unchanged (%d frequencies)\n', edit{1}, numel(axis));
end
end

function [spectra, freqs] = read_s2(S,D)
args = {'datatype','spec','subject','S2'};
[~,channels,freqs] = std_readdata(S,D,args{:},'channels',{'FPz'});
[~,components,axis] = std_readdata(S,D,args{:},'clusters',1);
assert(isequal(freqs,axis));
ids = S.cluster(1).comps(S.cluster(1).sets(1,:) == find(strcmp({S.datasetinfo.subject},'S2')));
[ids, order] = sort(ids);
assert(isequal(ids,1:32));
values = reshape(components{1},numel(freqs),[]);
spectra = double([channels{1}(:), values(:,order)]);
end
