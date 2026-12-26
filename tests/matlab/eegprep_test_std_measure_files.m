function eegprep_test_std_measure_files(mode)
% Run from the EEGPrep root, with the pinned eeglab and tests/matlab on MATLABPATH.
eeglab('nogui');
root = fullfile(pwd, 'measure_exchange');
if strcmp(mode, 'write')
    folder = fullfile(root, 'v6');
    mkdir(folder);
    EEG = pop_loadset(fullfile(pwd, 'sample_data', 'eeglab_data_epochs_ica.set'));
    EEG.subject = 'S01';
    EEG = pop_saveset(EEG, 'filename', 'run.set', 'filepath', folder);
    [S, A] = std_editset([], EEG, 'name', 'exchange', 'updatedat', 'off', ...
        'commands', {{'index', 1, 'subject', 'S01'}});
    A.data = double(A.data);
    S.datasetinfo.comps = [1 3];
    labels = {A.chanlocs([1 3]).labels};
    opts = {'erp','on','spec','on','erpim','on','ersp','on','itc','on', ...
        'erpimparams',{'smoothing',10,'nlines',10}, 'erspparams',{'freqs',[8 30],'nfreqs',4,'timesout',5,'cycles',0},'recompute','on'};
    [S,A] = std_precomp(S,A,labels,opts{:});
    [S,A] = std_precomp(S,A,'components','scalp','on',opts{:});
    S.cluster(1).sets = [1 1];
    S.cluster(1).comps = [1 3];
    S = pop_savestudy(S,A,'filename','exchange.study','filepath',folder);
    target = fullfile(root,'v73');
    mkdir(target);
    for file = dir(fullfile(folder,'*'))'
        if file.isdir, continue; end
        input = fullfile(folder,file.name);
        output = fullfile(target,file.name);
        if endsWith(input,{'.set','.fdt'})
            copyfile(input,output);
        else
            fields = load('-mat',input);
            save(output,'-struct','fields','-v7.3');
        end
    end
    fixture = load('-mat',fullfile(folder,'S01.dattimef'));
    fixture.datafiles = {'eeglab_data_epochs_ica.set'};
    save(fullfile(root,'S01.dattimef'),'-struct','fixture','-v6');
    runs = fullfile(root,'runs');
    mkdir(runs);
    subjects = {'B','A','B','B'};
    sessions = [1 1 1 2];
    P = repmat(A,1,4);
    T = S;
    T.datasetinfo = repmat(S.datasetinfo,1,4);
    for k = 1:4
        P(k).subject = subjects{k};
        P(k).session = sessions(k);
        P(k).run = k;
        if k == 3, P(k).data = 2*A.data; end
        P(k) = pop_saveset(P(k),'filename',sprintf('run%d.set',k),'filepath',runs);
        for field = {'filename','filepath','subject','session','run'}
            T.datasetinfo(k).(field{1}) = P(k).(field{1});
        end
        T.datasetinfo(k).index = k;
    end
    T.subject = unique(subjects);
    T.session = unique(sessions);
    [T,P] = std_precomp(T,P,labels(1),'erp','on','recompute','on');
    STUDY = T;
    save(fullfile(runs,'runs.study'),'STUDY','-v6');
    reference = readmeasures(S,A,labels{1});
    save(fullfile(root,'reference.mat'),'-struct','reference','-v6');
    original = load('-mat',fullfile(folder,'S01.daterp'));
    [~,B] = std_precomp(S,A,labels(1),'erp','on','erpparams',{'rmbase',[-195.3125 0]},'recompute','on');
    [~,D,t] = std_readdata(S,B,'channels',labels(1),'datatype','erp');
    baseline = D{1};
    save(fullfile(root,'baseline.mat'),'baseline','t','-v6');
    save(fullfile(folder,'S01.daterp'),'-struct','original','-v6');
else
    reference = load(fullfile(root,'reference.mat'));
    for version = {'v6','v73'}
        folder = fullfile(root,['python_' version{1}]);
        [S,A] = pop_loadstudy('filename','exchange.study','filepath',folder);
        assert(strcmp(A.filepath,folder));
        actual = readmeasures(S,A,A.chanlocs(1).labels);
        for field = fieldnames(reference)'
            key = field{1};
            x = double(reference.(key));
            y = double(actual.(key));
            assert(isequal(size(x),size(y)) && isequal(isnan(x),isnan(y)),key);
            err = max(abs(x(:)-y(:)),[],'omitnan');
            fprintf('%s %s abs=%g relative=%g\n',version{1},key,err,err/max(abs(x(:))));
            if endsWith(key,{'_axis','_freqs'})
                assert(isequal(x,y),key);
            elseif ismember(key,{'grid','x','y'})
                assert(err <= 1e-12,key);
            else
                assert(err <= 1e-5*max(abs(x(:))),key);
            end
        end
    end
end
end

function result = readmeasures(S,A,label)
S = pop_erpimparams(S,'default');
for kind = {'chan','comp'}
    options = {'channels',{label}};
    if strcmp(kind{1},'comp'), options = {'clusters',1}; end
    for measure = {'erp','spec','ersp','itc','erpim'}
        key = [kind{1} measure{1}];
        [~,D,t,f] = std_readdata(S,A,options{:},'datatype',measure{1});
        result.(key) = D{1};
        result.([key '_axis']) = t;
        if ismember(measure{1},{'ersp','itc'})
            result.([key '_freqs']) = f;
        end
        if ~strcmp(measure{1},'erpim')
            [~,D] = std_readdata(S,A,options{:},'datatype',measure{1},'singletrials','on');
            result.([key '_trials']) = D{1};
        end
    end
end
[~,images] = std_erspplot(S,A,'channels',{label},'noplot','on');
result.chanersp_db = images{1};
[result.grid,result.y,result.x] = std_readtopo(A,1,3);
end
