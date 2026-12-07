clear; clc;
rng(20260916, 'twister');

rootDir = 'C:\Users\lukua\Desktop\尿囊液性别检测';
sourceDir = fullfile(rootDir, '实验数据_整理');
spectraDir = fullfile(sourceDir, '拉曼实验数据');
workDir = fullfile(rootDir, 'analysis', 'real_data_baseline_2026-09-16');
figDir = fullfile(workDir, 'figures');
dataDir = fullfile(workDir, 'processed');
if ~exist(figDir, 'dir'), mkdir(figDir); end
if ~exist(dataDir, 'dir'), mkdir(dataDir); end

fprintf('Reading concentration and sex table...\n');
raw = readmatrix(fullfile(sourceDir, '尿囊液浓度光谱汇集表格.xlsx'), 'Sheet', 'Sheet1');
raw = raw(all(isfinite(raw(:,1:3)), 2), 1:3);
if size(raw,1) ~= 293
    error('Expected 293 numeric concentration rows, found %d.', size(raw,1));
end

expectedCounts = [42 42 37 38 38 31 40 37];
observedBlockCounts = [41 32 37 38 38 31 39 37];
if sum(observedBlockCounts) ~= size(raw,1)
    error('Concentration block counts do not sum to source row count.');
end

batch = zeros(size(raw,1),1);
cursor = 1;
for b = 1:8
    batch(cursor:cursor+observedBlockCounts(b)-1) = b;
    cursor = cursor + observedBlockCounts(b);
end

labelT = table(batch, raw(:,1), raw(:,2), raw(:,3), (2:size(raw,1)+1)', ...
    'VariableNames', {'batch','sample_id','concentration','sex','source_excel_row'});
labelT.duplicate_id = false(height(labelT),1);
for b = 1:8
    ids = labelT.sample_id(labelT.batch==b);
    u = unique(ids);
    for j = 1:numel(u)
        idx = find(labelT.batch==b & labelT.sample_id==u(j));
        if numel(idx) > 1
            labelT.duplicate_id(idx) = true;
        end
    end
end

fprintf('Reading and preprocessing Raman spectra...\n');
files = dir(fullfile(spectraDir, '**', '*.CSV'));
if isempty(files)
    files = dir(fullfile(spectraDir, '**', '*.csv'));
end
nFiles = numel(files);

specBatch = zeros(nFiles,1);
specId = zeros(nFiles,1);
specRepeat = zeros(nFiles,1);
relPath = strings(nFiles,1);
isCrossEggDuplicate = false(nFiles,1);

axisCrop = [];
Xraw = [];
Xbc = [];
Xder = [];
validSpectrum = false(nFiles,1);

for i = 1:nFiles
    [~, batchName] = fileparts(files(i).folder);
    tokBatch = regexp(batchName, '^ycy(\d+)$', 'tokens', 'once');
    if isempty(tokBatch), continue; end
    b = str2double(tokBatch{1});
    [~, stem, ~] = fileparts(files(i).name);
    if b <= 3
        tok = regexp(stem, '^(\d+)-(\d+)-(\d+)$', 'tokens', 'once');
        if isempty(tok), continue; end
        sid = str2double(tok{2});
        rep = str2double(tok{3});
    elseif b == 5
        tok = regexp(stem, '^(\d+)$', 'tokens', 'once');
        if isempty(tok), continue; end
        sid = str2double(tok{1});
        rep = 1;
    else
        tok = regexp(stem, '^(\d+)\.(\d+)$', 'tokens', 'once');
        if isempty(tok), continue; end
        sid = str2double(tok{1});
        rep = str2double(tok{2});
    end

    specBatch(i) = b;
    specId(i) = sid;
    specRepeat(i) = rep;
    relPath(i) = string(fullfile(batchName, files(i).name));
    isCrossEggDuplicate(i) = (b==4 && ((sid==15 && rep==3) || (sid==16 && rep==1)));

    a = readmatrix(fullfile(files(i).folder, files(i).name));
    if size(a,2) < 2 || size(a,1) < 1000
        continue;
    end
    ax = a(:,1);
    y = a(:,2);
    mask = ax >= 400 & ax <= 1800;
    axc = ax(mask);
    y = y(mask);
    if isempty(axisCrop)
        axisCrop = axc;
        nPts = numel(axisCrop);
        Xraw = nan(nFiles,nPts);
        Xbc = nan(nFiles,nPts);
        Xder = nan(nFiles,nPts);
    elseif numel(axc) ~= numel(axisCrop) || max(abs(axc-axisCrop)) > 1e-6
        continue;
    end

    ySmooth = sgolayfilt(y, 3, 11);
    baseline = movmean(movmin(ySmooth, 151), 151);
    yCorrected = ySmooth - baseline;
    yDerivative = gradient(yCorrected, axisCrop);
    Xraw(i,:) = snv(ySmooth)';
    Xbc(i,:) = snv(yCorrected)';
    Xder(i,:) = snv(yDerivative)';
    validSpectrum(i) = all(isfinite(Xbc(i,:))) && all(isfinite(Xder(i,:)));
end

specT = table(specBatch, specId, specRepeat, relPath, validSpectrum, isCrossEggDuplicate, ...
    'VariableNames', {'batch','sample_id','repeat_id','relative_path','valid_spectrum','cross_egg_duplicate'});

fprintf('Creating conservative egg-level mapping...\n');
safeLabel = ~labelT.duplicate_id & ismember(labelT.sex,[0 1]);
sampleRows = struct([]);
eggXraw = [];
eggXbc = [];
eggXder = [];
repeatCorrMedian = [];

for i = 1:height(labelT)
    if ~safeLabel(i), continue; end
    idx = find(specT.batch==labelT.batch(i) & specT.sample_id==labelT.sample_id(i) & ...
        specT.valid_spectrum & ~specT.cross_egg_duplicate);
    if isempty(idx), continue; end
    k = numel(sampleRows) + 1;
    sampleRows(k).egg_key = sprintf('B%d_E%02d', labelT.batch(i), labelT.sample_id(i));
    sampleRows(k).batch = labelT.batch(i);
    sampleRows(k).sample_id = labelT.sample_id(i);
    sampleRows(k).concentration = labelT.concentration(i);
    sampleRows(k).sex = labelT.sex(i);
    sampleRows(k).repeat_count = numel(idx);
    sampleRows(k).source_excel_row = labelT.source_excel_row(i);
    sampleRows(k).spectrum_files = strjoin(cellstr(specT.relative_path(idx)), ';');
    eggXraw(k,:) = mean(Xraw(idx,:),1,'omitnan'); %#ok<SAGROW>
    eggXbc(k,:) = mean(Xbc(idx,:),1,'omitnan'); %#ok<SAGROW>
    eggXder(k,:) = mean(Xder(idx,:),1,'omitnan'); %#ok<SAGROW>
    if numel(idx) > 1
        r = corr(Xraw(idx,:)');
        vals = r(triu(true(size(r)),1));
        repeatCorrMedian(k,1) = median(vals,'omitnan'); %#ok<SAGROW>
    else
        repeatCorrMedian(k,1) = NaN; %#ok<SAGROW>
    end
end

sampleT = struct2table(sampleRows);
sampleT.repeat_shape_correlation = repeatCorrMedian;
sampleT.sex_label = repmat("母",height(sampleT),1);
sampleT.sex_label(sampleT.sex==1) = "公";

fprintf('Building data quality table...\n');
qcRows = struct([]);
for b = 1:8
    labelRows = labelT(labelT.batch==b,:);
    labelIds = unique(labelRows.sample_id);
    duplicateIds = unique(labelRows.sample_id(labelRows.duplicate_id));
    spectrumIds = unique(specT.sample_id(specT.batch==b & specT.valid_spectrum));
    matchedIds = sampleT.sample_id(sampleT.batch==b);
    qcRows(b).batch = b;
    qcRows(b).expected_eggs = expectedCounts(b);
    qcRows(b).concentration_rows = height(labelRows);
    qcRows(b).unique_concentration_ids = numel(labelIds);
    qcRows(b).duplicate_concentration_ids = joinNums(duplicateIds);
    qcRows(b).missing_concentration_ids = joinNums(setdiff((1:expectedCounts(b))',labelIds));
    qcRows(b).spectral_files = sum(specT.batch==b);
    qcRows(b).unique_spectral_ids = numel(spectrumIds);
    qcRows(b).missing_spectral_ids = joinNums(setdiff((1:expectedCounts(b))',spectrumIds));
    qcRows(b).safe_matched_eggs = numel(matchedIds);
    qcRows(b).spectra_used = sum(ismember(specT.sample_id,matchedIds) & specT.batch==b & specT.valid_spectrum & ~specT.cross_egg_duplicate);
end
qcT = struct2table(qcRows);

writetable(labelT, fullfile(dataDir,'concentration_sex_source_rows.csv'));
writetable(specT, fullfile(dataDir,'spectrum_file_index.csv'));
writetable(sampleT, fullfile(dataDir,'master_egg_table_safe.csv'));
writetable(qcT, fullfile(dataDir,'batch_qc.csv'));
writematrix(axisCrop, fullfile(dataDir,'spectral_axis_400_1800.csv'));
save(fullfile(dataDir,'egg_mean_spectra_preprocessed.mat'), 'axisCrop','eggXraw','eggXbc','eggXder','sampleT','qcT','-v7.3');

fprintf('Running nested random egg-level CV...\n');
Xset = {eggXraw, eggXbc, eggXder};
prepNames = ["Smoothed SNV", "Baseline-corrected SNV", "First derivative SNV"];
y = sampleT.sex;
c = sampleT.concentration;
batches = sampleT.batch;
keys = string(sampleT.egg_key);

[metricsRandom, predRandom] = runEvaluation(Xset, prepNames, y, c, batches, keys, 'Random 5-fold CV', 20260916);
writetable(metricsRandom, fullfile(dataDir,'fold_metrics_random_cv.csv'));
writetable(predRandom, fullfile(dataDir,'predictions_random_cv.csv'));

fprintf('Running leave-one-batch-out evaluation...\n');
[metricsLobo, predLobo] = runEvaluation(Xset, prepNames, y, c, batches, keys, 'Leave-one-batch-out', 20260917);
writetable(metricsLobo, fullfile(dataDir,'fold_metrics_leave_one_batch_out.csv'));
writetable(predLobo, fullfile(dataDir,'predictions_leave_one_batch_out.csv'));

metricsAll = [metricsRandom; metricsLobo];
summaryT = aggregateMetrics(metricsAll);
writetable(summaryT, fullfile(dataDir,'model_metrics_summary.csv'));

fprintf('Creating figures...\n');
makeFigures(figDir, axisCrop, eggXbc, sampleT, metricsRandom, metricsLobo, predRandom);

summary = struct();
summary.generated_at = char(datetime('now','Format','yyyy-MM-dd HH:mm:ss'));
summary.source_concentration_rows = height(labelT);
summary.expected_eggs = sum(expectedCounts);
summary.safe_matched_eggs = height(sampleT);
summary.spectral_files_total = height(specT);
summary.spectral_files_used = sum(qcT.spectra_used);
summary.excluded_duplicate_label_rows = sum(labelT.duplicate_id);
summary.excluded_cross_egg_duplicate_spectra = sum(specT.cross_egg_duplicate);
summary.sex_female_0 = sum(sampleT.sex==0);
summary.sex_male_1 = sum(sampleT.sex==1);
summary.median_repeat_shape_correlation = median(sampleT.repeat_shape_correlation,'omitnan');
summary.random_cv = table2struct(summaryT(summaryT.scheme=="Random 5-fold CV",:));
summary.leave_one_batch_out = table2struct(summaryT(summaryT.scheme=="Leave-one-batch-out",:));
fid = fopen(fullfile(dataDir,'analysis_summary.json'),'w','n','UTF-8');
    fwrite(fid, jsonencode(summary, 'PrettyPrint', true), 'char');
fclose(fid);

fprintf('Completed. Safe matched eggs: %d.\n', height(sampleT));
disp(summaryT);


function z = snv(x)
    x = x(:);
    s = std(x,0,'omitnan');
    if ~isfinite(s) || s < eps
        z = zeros(size(x));
    else
        z = (x - mean(x,'omitnan')) ./ s;
    end
end

function s = joinNums(v)
    if isempty(v)
        s = "";
    else
        s = strjoin(string(v(:)'), ',');
    end
end

function foldId = stratifiedFolds(y, k, seed)
    rng(seed,'twister');
    foldId = zeros(numel(y),1);
    classes = unique(y(:))';
    for cls = classes
        idx = find(y==cls);
        idx = idx(randperm(numel(idx)));
        assignments = repmat((1:k)',ceil(numel(idx)/k),1);
        foldId(idx) = assignments(1:numel(idx));
    end
end

function [metricsT, predT] = runEvaluation(Xset, prepNames, y, c, batches, keys, scheme, seed)
    if strcmp(scheme,'Random 5-fold CV')
        foldId = stratifiedFolds(y,5,seed);
        foldValues = (1:5)';
    else
        foldId = batches;
        foldValues = unique(batches);
    end

    metricsTemplate = metricRow("",0,"",struct('balanced_accuracy',NaN,'sensitivity',NaN,'specificity',NaN,'accuracy',NaN),NaN,NaN,NaN,"","");
    metricsRows = repmat(metricsTemplate,0,1);
    predTemplate = struct('scheme',"",'fold',0,'model',"",'egg_key',"",'batch',0,'true_sex',0, ...
        'predicted_sex',NaN,'classification_score',NaN,'true_concentration',NaN,'predicted_concentration',NaN);
    predRows = repmat(predTemplate,0,1);
    mCounter = 0;
    pCounter = 0;
    for fi = 1:numel(foldValues)
        foldValue = foldValues(fi);
        te = foldId==foldValue;
        tr = ~te;
        inner = stratifiedFolds(y(tr),4,seed+100+fi);

        [thr, direction] = tuneConcentrationThreshold(c(tr),y(tr));
        if direction < 0
            pred = double(c(te) <= thr);
            score = -c(te);
        else
            pred = double(c(te) >= thr);
            score = c(te);
        end
        [m,auc] = classMetrics(y(te),pred,score);
        mCounter=mCounter+1;
        metricsRows(mCounter)=metricRow(scheme,foldValue,'Concentration threshold',m,auc,NaN,NaN,'Measured concentration',sprintf('threshold=%.6g',thr));
        pCounter = appendClassPred(predRows,pCounter,scheme,foldValue,'Concentration threshold',keys(te),batches(te),y(te),pred,score,c(te),nan(sum(te),1)); predRows=pCounter.rows; pCounter=pCounter.count;

        best = tunePLSDA(Xset,prepNames,y(tr),inner);
        [pred,score] = fitPredictPLSDA(Xset{best.prep}(tr,:),y(tr),Xset{best.prep}(te,:),best.ncomp);
        [m,auc] = classMetrics(y(te),pred,score);
        mCounter=mCounter+1;
        metricsRows(mCounter)=metricRow(scheme,foldValue,'PLS-DA',m,auc,NaN,NaN,prepNames(best.prep),sprintf('ncomp=%d',best.ncomp));
        pCounter = appendClassPred(predRows,pCounter,scheme,foldValue,'PLS-DA',keys(te),batches(te),y(te),pred,score,c(te),nan(sum(te),1)); predRows=pCounter.rows; pCounter=pCounter.count;

        best = tuneSVM(Xset,prepNames,y(tr),inner,'linear');
        [pred,score] = fitPredictSVM(Xset{best.prep}(tr,:),y(tr),Xset{best.prep}(te,:),best.npc,best.C,'linear');
        [m,auc] = classMetrics(y(te),pred,score);
        mCounter=mCounter+1;
        metricsRows(mCounter)=metricRow(scheme,foldValue,'PCA + linear SVM',m,auc,NaN,NaN,prepNames(best.prep),sprintf('PC=%d,C=%g',best.npc,best.C));
        pCounter = appendClassPred(predRows,pCounter,scheme,foldValue,'PCA + linear SVM',keys(te),batches(te),y(te),pred,score,c(te),nan(sum(te),1)); predRows=pCounter.rows; pCounter=pCounter.count;

        best = tuneSVM(Xset,prepNames,y(tr),inner,'rbf');
        [pred,score] = fitPredictSVM(Xset{best.prep}(tr,:),y(tr),Xset{best.prep}(te,:),best.npc,best.C,'rbf');
        [m,auc] = classMetrics(y(te),pred,score);
        mCounter=mCounter+1;
        metricsRows(mCounter)=metricRow(scheme,foldValue,'PCA + RBF SVM',m,auc,NaN,NaN,prepNames(best.prep),sprintf('PC=%d,C=%g',best.npc,best.C));
        pCounter = appendClassPred(predRows,pCounter,scheme,foldValue,'PCA + RBF SVM',keys(te),batches(te),y(te),pred,score,c(te),nan(sum(te),1)); predRows=pCounter.rows; pCounter=pCounter.count;

        best = tuneMultiPLS(Xset,prepNames,y(tr),c(tr),inner);
        [pred,score] = fitPredictMultiPLS(Xset{best.prep}(tr,:),y(tr),c(tr),Xset{best.prep}(te,:),best.ncomp,best.alpha);
        [m,auc] = classMetrics(y(te),pred,score);
        mCounter=mCounter+1;
        metricsRows(mCounter)=metricRow(scheme,foldValue,'Multitask PLS2',m,auc,NaN,NaN,prepNames(best.prep),sprintf('ncomp=%d,alpha=%g',best.ncomp,best.alpha));
        pCounter = appendClassPred(predRows,pCounter,scheme,foldValue,'Multitask PLS2',keys(te),batches(te),y(te),pred,score,c(te),nan(sum(te),1)); predRows=pCounter.rows; pCounter=pCounter.count;

        best = tunePLSR(Xset,prepNames,c(tr),inner);
        predConc = fitPredictPLSR(Xset{best.prep}(tr,:),c(tr),Xset{best.prep}(te,:),best.ncomp);
        rmse = sqrt(mean((c(te)-predConc).^2));
        r2 = 1 - sum((c(te)-predConc).^2)/sum((c(te)-mean(c(te))).^2);
        mCounter=mCounter+1;
        metricsRows(mCounter)=metricRow(scheme,foldValue,'PLSR concentration',struct('balanced_accuracy',NaN,'sensitivity',NaN,'specificity',NaN,'accuracy',NaN),NaN,rmse,r2,prepNames(best.prep),sprintf('ncomp=%d',best.ncomp));
        pCounter = appendClassPred(predRows,pCounter,scheme,foldValue,'PLSR concentration',keys(te),batches(te),y(te),nan(sum(te),1),nan(sum(te),1),c(te),predConc); predRows=pCounter.rows; pCounter=pCounter.count;

        fprintf('%s fold %d/%d complete.\n', scheme, fi, numel(foldValues));
    end
    metricsT = struct2table(metricsRows);
    predT = struct2table(predRows);
end

function out = appendClassPred(rows,count,scheme,foldValue,model,keys,batches,y,pred,score,conc,predConc)
    for i=1:numel(y)
        count=count+1;
        rows(count).scheme=string(scheme);
        rows(count).fold=foldValue;
        rows(count).model=string(model);
        rows(count).egg_key=keys(i);
        rows(count).batch=batches(i);
        rows(count).true_sex=y(i);
        rows(count).predicted_sex=pred(i);
        rows(count).classification_score=score(i);
        rows(count).true_concentration=conc(i);
        rows(count).predicted_concentration=predConc(i);
    end
    out=struct('rows',rows,'count',count);
end

function row = metricRow(scheme,foldValue,model,m,auc,rmse,r2,prep,params)
    row=struct('scheme',string(scheme),'fold',foldValue,'model',string(model), ...
        'balanced_accuracy',m.balanced_accuracy,'auc',auc,'sensitivity',m.sensitivity, ...
        'specificity',m.specificity,'accuracy',m.accuracy,'rmse_concentration',rmse, ...
        'r2_concentration',r2,'preprocessing',string(prep),'parameters',string(params));
end

function [thr,direction] = tuneConcentrationThreshold(c,y)
    vals=sort(unique(c));
    candidates=[vals(1)-eps; (vals(1:end-1)+vals(2:end))/2; vals(end)+eps];
    best=-Inf; thr=candidates(1); direction=-1;
    for d=[-1 1]
        for t=candidates'
            if d<0, pred=double(c<=t); else, pred=double(c>=t); end
            m=classMetrics(y,pred,(-d)*c);
            if m.balanced_accuracy>best
                best=m.balanced_accuracy; thr=t; direction=d;
            end
        end
    end
end

function best = tunePLSDA(Xset,prepNames,y,foldId) %#ok<INUSD>
    comps=[2 4 8 12 16];
    bestScore=-Inf; best=struct('prep',1,'ncomp',2);
    for p=1:numel(Xset)
        X=Xset{p};
        for nc=comps
            predAll=nan(size(y)); scoreAll=nan(size(y));
            for f=unique(foldId)'
                te=foldId==f; tr=~te;
                try
                    [predAll(te),scoreAll(te)]=fitPredictPLSDA(X(tr,:),y(tr),X(te,:),nc);
                catch
                    predAll(te)=0; scoreAll(te)=0;
                end
            end
            m=classMetrics(y,predAll,scoreAll);
            if m.balanced_accuracy>bestScore
                bestScore=m.balanced_accuracy; best=struct('prep',p,'ncomp',nc);
            end
        end
    end
end

function [pred,score] = fitPredictPLSDA(Xtr,ytr,Xte,ncomp)
    ncomp=min([ncomp,size(Xtr,1)-2,size(Xtr,2)]);
    [~,~,~,~,beta]=plsregress(Xtr,ytr,ncomp);
    score=[ones(size(Xte,1),1) Xte]*beta;
    pred=double(score>=0.5);
end

function best = tuneMultiPLS(Xset,prepNames,y,c,foldId) %#ok<INUSD>
    comps=[2 4 8 12 16];
    alphas=[0.25 0.5 1];
    bestScore=-Inf; best=struct('prep',1,'ncomp',2,'alpha',0.25);
    for p=1:numel(Xset)
        X=Xset{p};
        for nc=comps
            for a=alphas
                predAll=nan(size(y)); scoreAll=nan(size(y));
                for f=unique(foldId)'
                    te=foldId==f; tr=~te;
                    try
                        [predAll(te),scoreAll(te)]=fitPredictMultiPLS(X(tr,:),y(tr),c(tr),X(te,:),nc,a);
                    catch
                        predAll(te)=0; scoreAll(te)=0;
                    end
                end
                m=classMetrics(y,predAll,scoreAll);
                if m.balanced_accuracy>bestScore
                    bestScore=m.balanced_accuracy; best=struct('prep',p,'ncomp',nc,'alpha',a);
                end
            end
        end
    end
end

function [pred,score] = fitPredictMultiPLS(Xtr,ytr,ctr,Xte,ncomp,alpha)
    ncomp=min([ncomp,size(Xtr,1)-2,size(Xtr,2)]);
    cz=(ctr-mean(ctr))/std(ctr);
    Y=[ytr alpha*cz];
    [~,~,~,~,beta]=plsregress(Xtr,Y,ncomp);
    yhat=[ones(size(Xte,1),1) Xte]*beta;
    score=yhat(:,1);
    pred=double(score>=0.5);
end

function best = tunePLSR(Xset,prepNames,c,foldId) %#ok<INUSD>
    comps=[2 4 8 12 16];
    bestScore=Inf; best=struct('prep',1,'ncomp',2);
    for p=1:numel(Xset)
        X=Xset{p};
        for nc=comps
            predAll=nan(size(c));
            for f=unique(foldId)'
                te=foldId==f; tr=~te;
                try
                    predAll(te)=fitPredictPLSR(X(tr,:),c(tr),X(te,:),nc);
                catch
                    predAll(te)=mean(c(tr));
                end
            end
            rmse=sqrt(mean((c-predAll).^2));
            if rmse<bestScore
                bestScore=rmse; best=struct('prep',p,'ncomp',nc);
            end
        end
    end
end

function pred = fitPredictPLSR(Xtr,ctr,Xte,ncomp)
    ncomp=min([ncomp,size(Xtr,1)-2,size(Xtr,2)]);
    [~,~,~,~,beta]=plsregress(Xtr,ctr,ncomp);
    pred=[ones(size(Xte,1),1) Xte]*beta;
end

function best = tuneSVM(Xset,prepNames,y,foldId,kernel) %#ok<INUSD>
    pcs=[5 10 20];
    Cs=[0.1 1 10];
    bestScore=-Inf; best=struct('prep',1,'npc',5,'C',1);
    for p=1:numel(Xset)
        X=Xset{p};
        for npc=pcs
            for C=Cs
                predAll=nan(size(y)); scoreAll=nan(size(y));
                for f=unique(foldId)'
                    te=foldId==f; tr=~te;
                    try
                        [predAll(te),scoreAll(te)]=fitPredictSVM(X(tr,:),y(tr),X(te,:),npc,C,kernel);
                    catch
                        predAll(te)=mode(y(tr)); scoreAll(te)=0;
                    end
                end
                m=classMetrics(y,predAll,scoreAll);
                if m.balanced_accuracy>bestScore
                    bestScore=m.balanced_accuracy; best=struct('prep',p,'npc',npc,'C',C);
                end
            end
        end
    end
end

function [pred,scorePos] = fitPredictSVM(Xtr,ytr,Xte,npc,C,kernel)
    npc=min([npc,size(Xtr,1)-2,size(Xtr,2)]);
    [coeff,scoreTr,~,~,~,mu]=pca(Xtr,'NumComponents',npc);
    scoreTe=(Xte-mu)*coeff;
    if strcmp(kernel,'linear')
        mdl=fitcsvm(scoreTr,ytr,'KernelFunction','linear','BoxConstraint',C,'Standardize',true,'ClassNames',[0;1]);
    else
        mdl=fitcsvm(scoreTr,ytr,'KernelFunction','rbf','KernelScale','auto','BoxConstraint',C,'Standardize',true,'ClassNames',[0;1]);
    end
    [pred,scores]=predict(mdl,scoreTe);
    posCol=find(mdl.ClassNames==1,1);
    scorePos=scores(:,posCol);
end

function [m,auc] = classMetrics(y,pred,score)
    y=y(:); pred=pred(:); score=score(:);
    tp=sum(y==1 & pred==1); fn=sum(y==1 & pred==0);
    tn=sum(y==0 & pred==0); fp=sum(y==0 & pred==1);
    sens=tp/max(1,tp+fn); spec=tn/max(1,tn+fp);
    m=struct('balanced_accuracy',(sens+spec)/2,'sensitivity',sens,'specificity',spec,'accuracy',mean(y==pred));
    if numel(unique(y))<2 || all(~isfinite(score))
        auc=NaN;
    else
        [~,~,~,auc]=perfcurve(y,score,1);
    end
end

function summaryT = aggregateMetrics(metricsT)
    schemes=unique(metricsT.scheme,'stable');
    models=unique(metricsT.model,'stable');
    rows=struct([]); k=0;
    for si=1:numel(schemes)
        for mi=1:numel(models)
            idx=metricsT.scheme==schemes(si) & metricsT.model==models(mi);
            if ~any(idx), continue; end
            k=k+1;
            rows(k).scheme=schemes(si);
            rows(k).model=models(mi);
            rows(k).folds=sum(idx);
            rows(k).balanced_accuracy_mean=mean(metricsT.balanced_accuracy(idx),'omitnan');
            rows(k).balanced_accuracy_sd=std(metricsT.balanced_accuracy(idx),'omitnan');
            rows(k).auc_mean=mean(metricsT.auc(idx),'omitnan');
            rows(k).auc_sd=std(metricsT.auc(idx),'omitnan');
            rows(k).sensitivity_mean=mean(metricsT.sensitivity(idx),'omitnan');
            rows(k).specificity_mean=mean(metricsT.specificity(idx),'omitnan');
            rows(k).rmse_concentration_mean=mean(metricsT.rmse_concentration(idx),'omitnan');
            rows(k).r2_concentration_mean=mean(metricsT.r2_concentration(idx),'omitnan');
        end
    end
    summaryT=struct2table(rows);
end

function makeFigures(figDir,axisCrop,X,sampleT,metricsRandom,metricsLobo,predRandom)
    colors=[0 114 178; 213 94 0; 0 158 115; 204 121 167; 86 180 233; 230 159 0]/255;
    set(groot,'defaultAxesFontName','Arial','defaultTextFontName','Arial');

    f=figure('Color','w','Position',[100 100 760 520]);
    hold on;
    for cls=0:1
        vals=sampleT.concentration(sampleT.sex==cls);
        x=(cls+1)+0.16*(rand(size(vals))-0.5);
        scatter(x,vals,28,'filled','MarkerFaceColor',colors(cls+1,:),'MarkerFaceAlpha',0.55);
        boxchart((cls+1)*ones(size(vals)),vals,'BoxFaceColor',colors(cls+1,:),'MarkerStyle','none');
    end
    xlim([0.5 2.5]); xticks([1 2]); xticklabels({'Female (0)','Male (1)'});
    ylabel('Concentration (reported units)');
    title(sprintf('Concentration by verified sex (n = %d eggs)',height(sampleT)));
    grid on; box off;
    exportgraphics(f,fullfile(figDir,'concentration_by_sex.png'),'Resolution',300);
    exportgraphics(f,fullfile(figDir,'concentration_by_sex.pdf'),'ContentType','vector'); close(f);

    f=figure('Color','w','Position',[100 100 900 520]); hold on;
    for cls=0:1
        x=X(sampleT.sex==cls,:);
        mu=mean(x,1); se=std(x,0,1)/sqrt(size(x,1));
        fill([axisCrop;flipud(axisCrop)]',[mu-se fliplr(mu+se)],colors(cls+1,:),'FaceAlpha',0.16,'EdgeColor','none');
        plot(axisCrop,mu,'LineWidth',1.6,'Color',colors(cls+1,:));
    end
    xlabel('Raman shift (reported axis; cm^{-1} to be confirmed)'); ylabel('Preprocessed intensity (a.u.)');
    legend({'Female 95% band','Female mean','Male 95% band','Male mean'},'Location','best','Box','off');
    title('Egg-level mean spectra after baseline correction and SNV'); grid on; box off;
    exportgraphics(f,fullfile(figDir,'mean_spectra_by_sex.png'),'Resolution',300);
    exportgraphics(f,fullfile(figDir,'mean_spectra_by_sex.pdf'),'ContentType','vector'); close(f);

    [~,score,~,~,explained]=pca(X,'NumComponents',2);
    f=figure('Color','w','Position',[100 100 1000 430]);
    subplot(1,2,1); hold on;
    for cls=0:1
        idx=sampleT.sex==cls;
        scatter(score(idx,1),score(idx,2),35,'filled','MarkerFaceColor',colors(cls+1,:),'MarkerFaceAlpha',0.65);
    end
    xlabel(sprintf('PC1 (%.1f%%)',explained(1))); ylabel(sprintf('PC2 (%.1f%%)',explained(2)));
    title('Color by verified sex'); legend({'Female','Male'},'Box','off'); grid on; box off;
    subplot(1,2,2); hold on;
    batchColors=lines(8);
    for b=1:8
        idx=sampleT.batch==b;
        scatter(score(idx,1),score(idx,2),35,'filled','MarkerFaceColor',batchColors(b,:),'MarkerFaceAlpha',0.65);
    end
    xlabel(sprintf('PC1 (%.1f%%)',explained(1))); ylabel(sprintf('PC2 (%.1f%%)',explained(2)));
    title('Color by experimental batch'); legend(compose('Batch %d',1:8),'Location','eastoutside','Box','off'); grid on; box off;
    exportgraphics(f,fullfile(figDir,'pca_sex_and_batch.png'),'Resolution',300);
    exportgraphics(f,fullfile(figDir,'pca_sex_and_batch.pdf'),'ContentType','vector'); close(f);

    classModels=["Concentration threshold","PLS-DA","PCA + linear SVM","PCA + RBF SVM","Multitask PLS2"];
    meanBA=zeros(numel(classModels),1); sdBA=meanBA; meanAUC=meanBA; sdAUC=meanBA;
    for i=1:numel(classModels)
        idx=metricsRandom.model==classModels(i);
        meanBA(i)=mean(metricsRandom.balanced_accuracy(idx),'omitnan'); sdBA(i)=std(metricsRandom.balanced_accuracy(idx),'omitnan');
        meanAUC(i)=mean(metricsRandom.auc(idx),'omitnan'); sdAUC(i)=std(metricsRandom.auc(idx),'omitnan');
    end
    f=figure('Color','w','Position',[100 100 980 520]);
    vals=[meanBA meanAUC]; errs=[sdBA sdAUC];
    bh=bar(vals,'grouped'); bh(1).FaceColor=colors(3,:); bh(2).FaceColor=colors(1,:); hold on;
    ngroups=size(vals,1); nbars=size(vals,2); groupwidth=min(0.8,nbars/(nbars+1.5));
    for i=1:nbars
        x=(1:ngroups)-groupwidth/2+(2*i-1)*groupwidth/(2*nbars);
        errorbar(x,vals(:,i),errs(:,i),'k','linestyle','none','LineWidth',1);
    end
    ylim([0 1.05]); ylabel('Score'); xticks(1:numel(classModels)); xticklabels(strrep(classModels,' + ',' + ')); xtickangle(18);
    legend({'Balanced accuracy','AUC'},'Location','southoutside','Orientation','horizontal','Box','off');
    title('Nested egg-level random 5-fold cross-validation (mean ± SD)'); grid on; box off;
    exportgraphics(f,fullfile(figDir,'random_cv_model_comparison.png'),'Resolution',300);
    exportgraphics(f,fullfile(figDir,'random_cv_model_comparison.pdf'),'ContentType','vector'); close(f);

    heat=nan(numel(classModels),8);
    for i=1:numel(classModels)
        for b=1:8
            idx=metricsLobo.model==classModels(i) & metricsLobo.fold==b;
            if any(idx), heat(i,b)=metricsLobo.balanced_accuracy(idx); end
        end
    end
    f=figure('Color','w','Position',[100 100 900 430]);
    h=heatmap(compose('Batch %d',1:8),classModels,heat,'Colormap',parula,'ColorLimits',[0 1]);
    h.Title='Leave-one-batch-out balanced accuracy'; h.XLabel='Held-out batch'; h.YLabel='Model'; h.CellLabelFormat='%.2f';
    exportgraphics(f,fullfile(figDir,'lobo_balanced_accuracy_heatmap.png'),'Resolution',300); close(f);

    pr=predRandom(predRandom.model=="PLSR concentration",:);
    f=figure('Color','w','Position',[100 100 600 520]);
    scatter(pr.true_concentration,pr.predicted_concentration,35,pr.true_sex,'filled','MarkerFaceAlpha',0.65); hold on;
    mn=min([pr.true_concentration;pr.predicted_concentration]); mx=max([pr.true_concentration;pr.predicted_concentration]);
    plot([mn mx],[mn mx],'k--','LineWidth',1.2);
    xlabel('Measured concentration'); ylabel('Predicted concentration'); title('Nested 5-fold PLSR predictions'); grid on; box off;
    cb=colorbar; cb.Ticks=[0 1]; cb.TickLabels={'Female','Male'};
    exportgraphics(f,fullfile(figDir,'plsr_concentration_predictions.png'),'Resolution',300);
    exportgraphics(f,fullfile(figDir,'plsr_concentration_predictions.pdf'),'ContentType','vector'); close(f);
end
