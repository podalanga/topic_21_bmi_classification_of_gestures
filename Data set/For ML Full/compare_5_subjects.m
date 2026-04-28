 clc;
clear;
close all;

%% =====================================================
%% PARAMETERS
%% =====================================================

Fs = 2000;
window_ms = 200;

win = round(Fs*window_ms/1000);
overlap = round(win/2);

FeatureNames = {'RMS','MAV','WL','ZC','SSC','WAMP',...
                'MNF','MDF','Entropy','WaveletEnergy'};

nFeatures = length(FeatureNames);

%% =====================================================
%% MANUAL SUBJECT DATA (EDIT ONLY HERE)
%% =====================================================

subjects = {

%% -------- Patient 1 --------
{'A1_Ball_high_t1.mat'
 'A1_Ball_high_t2.mat'
 'A1_Ball_high_t3.mat'
 'A1_Ball_high_t4.mat'
 'A1_Ball_high_t5.mat'}

%% -------- Patient 2 --------
{'A2_Ball_high_t1.mat'
 'A2_Ball_high_t2.mat'
 'A2_Ball_high_t3.mat'
 'A2_Ball_high_t4.mat'
 'A2_Ball_high_t5.mat'
 'A2_Ball_high_t6.mat'
 'A2_Ball_high_t7.mat'}

%% -------- Patient 3 --------
{'A3_Ball_high_t1.mat'
 'A3_Ball_high_t2.mat'
 'A3_Ball_high_t3.mat'
 'A3_Ball_high_t4.mat'
 'A3_Ball_high_t5.mat'
 'A3_Ball_high_t6.mat'}

%% -------- Patient 4 --------
{'A4_Ball_high_t1.mat'
 'A4_Ball_high_t2.mat'
 'A4_Ball_high_t3.mat'
 'A4_Ball_high_t4.mat'
 'A4_Ball_high_t5.mat'}

%% -------- Patient 5 --------
{'A5_Ball_high_t1.mat'
 'A5_Ball_high_t2.mat'
 'A5_Ball_high_t3.mat'
 'A5_Ball_high_t4.mat'
 'A5_Ball_high_t5.mat'}

%% -------- Patient 6 --------
{'A6_Ball_high_t1.mat'
 'A6_Ball_high_t2.mat'
 'A6_Ball_high_t3.mat'
 'A6_Ball_high_t4.mat'
 'A6_Ball_high_t5.mat'
 'A6_Ball_high_t6.mat'
 'A6_Ball_high_t7.mat'}

%% -------- Patient 7 --------
{'A7_Ball_high_t1.mat'
 'A7_Ball_high_t2.mat'
 'A7_Ball_high_t3.mat'
 'A7_Ball_high_t4.mat'
 'A7_Ball_high_t5.mat'
 'A7_Ball_high_t6.mat'
 'A7_Ball_high_t7.mat'}

%% -------- Patient 8 --------
{'A8_Ball_high_t1.mat'
 'A8_Ball_high_t2.mat'
 'A8_Ball_high_t3.mat'
 'A8_Ball_high_t4.mat'
 'A8_Ball_high_t5.mat'
 'A8_Ball_high_t6.mat'
 'A8_Ball_high_t7.mat'}

%% -------- Patient 9 --------
{'A9_Ball_high_t1.mat'
 'A9_Ball_high_t2.mat'
 'A9_Ball_high_t3.mat'
 'A9_Ball_high_t4.mat'
 'A9_Ball_high_t5.mat'
 'A9_Ball_high_t6.mat'
 'A9_Ball_high_t7.mat'
 'A9_Ball_high_t8.mat'
 'A9_Ball_high_t9.mat'}
};

nSubjects = length(subjects);
fprintf('Loaded %d patients\n',nSubjects);

%% =====================================================
%% FILTER DESIGN
%% =====================================================

[b,a] = butter(4,[20 450]/(Fs/2),'bandpass');

%% =====================================================
%% FEATURE STORAGE
%% =====================================================

Features = cell(nSubjects,1);
maxChannels = 0;

%% =====================================================
%% FEATURE EXTRACTION LOOP
%% =====================================================

for s = 1:nSubjects

    fprintf('\nProcessing Subject %d\n',s);

    trial_files = subjects{s};
    nTrials = length(trial_files);

    SubjectTrials = cell(nTrials,1);

    for t = 1:nTrials

        %% LOAD DATA
        data = load(trial_files{t});
        vars = fieldnames(data);
        EMG = double(data.(vars{1}));

        %% Ensure samples × channels
        [r,c] = size(EMG);
        if r < c
            EMG = EMG';
        end

        nChannels = size(EMG,2);
        maxChannels = max(maxChannels,nChannels);

        TrialFeatures = nan(nChannels,nFeatures);

        %% CHANNEL LOOP
        for ch = 1:nChannels

            raw_signal = EMG(:,ch);
            raw_signal(~isfinite(raw_signal)) = 0;

            if length(raw_signal) < 30
                continue
            end

            %% ---------- BANDPASS FILTER ----------
            signal_filt = filtfilt(b,a,raw_signal);

            %% ---------- RECTIFICATION (TIME FEATURES) ----------
            signal_rect = abs(signal_filt);

            idx = 1;
            feat_temp = [];

            while idx+win-1 <= length(signal_filt)

                seg_freq = signal_filt(idx:idx+win-1); % NON-RECTIFIED
                seg_time = signal_rect(idx:idx+win-1); % RECTIFIED

                %% TIME FEATURES
                RMS = sqrt(mean(seg_time.^2));
                MAV = mean(seg_time);
                WL  = sum(abs(diff(seg_time)));

                thresh = 0.01*max(seg_time);

                ZC = sum(abs(diff(seg_freq>0)));

                SSC = sum((seg_time(2:end-1)-seg_time(1:end-2)).*...
                          (seg_time(2:end-1)-seg_time(3:end))>thresh);

                WAMP = sum(abs(diff(seg_time))>thresh);

                %% FREQUENCY FEATURES (CORRECTED)
                N = length(seg_freq);
                f = (0:N-1)*(Fs/N);

                Y = abs(fft(seg_freq));
                P = Y.^2 + eps;

                MNF = sum(f'.*P)/sum(P);
                MDF = f(find(cumsum(P)>=sum(P)/2,1));

                %% ENTROPY
                p = seg_time/sum(seg_time+eps);
                Entropy = -sum(p.*log2(p+eps));

                %% WAVELET ENERGY
                [cfs,~] = wavedec(seg_time,4,'db4');
                WaveletEnergy = sum(cfs.^2);

                feat_temp = [feat_temp;
                    RMS MAV WL ZC SSC WAMP MNF MDF Entropy WaveletEnergy];

                idx = idx + (win-overlap);
            end

            if ~isempty(feat_temp)
                TrialFeatures(ch,:) = mean(feat_temp,1);
            end
        end

        SubjectTrials{t} = TrialFeatures;
    end

    Features{s} = SubjectTrials;
end

disp('Feature extraction complete');

%% =====================================================
%% BUILD POPULATION MATRIX
%% =====================================================

AllData = [];
Labels = [];
TrialData = [];
TrialLabels = [];

for s = 1:nSubjects

    trials = Features{s};

    for t = 1:length(trials)

        feat = trials{t};

        if isempty(feat)
            continue
        end

        AllData = [AllData; feat];
        Labels  = [Labels; s*ones(size(feat,1),1)];

        % Use one sample per trial to avoid pseudo-replication across channels
        trialMean = mean(feat,1,'omitnan');
        if all(isfinite(trialMean))
            TrialData = [TrialData; trialMean];
            TrialLabels = [TrialLabels; s];
        end
    end
end

valid = ~any(isnan(AllData),2);
AllData = AllData(valid,:);
Labels  = Labels(valid);

disp('Population matrix ready');
fprintf('Channel-level rows: %d | Trial-level rows: %d\n',size(AllData,1),size(TrialData,1));

%% =====================================================
%% BOXPLOT VISUALIZATION (ONE FIGURE PER FEATURE)
%% =====================================================
% Create one figure per feature (separate plots) instead of a tiled layout.
for f = 1:nFeatures
    figure('Name',FeatureNames{f},'NumberTitle','off');
    boxplot(AllData(:,f),Labels,'Whisker',1.5)
    title(['Population Distribution - ',FeatureNames{f}])
    xlabel('Patients')
    ylabel('Feature Value')
    grid on
end


%% =====================================================
%% SIMPLE ONE-WAY ANOVA (TRIAL-LEVEL) + TUKEY HSD + FDR
%% =====================================================

disp('------ ANOVA RESULTS ------')

alpha = 0.05;
pRaw = nan(nFeatures,1);
statsCell = cell(nFeatures,1);

for f = 1:nFeatures
    % Run one-way ANOVA on trial-level means (one row per trial)
    [p,~,stats] = anova1(TrialData(:,f),TrialLabels,'off');
    pRaw(f) = p;
    statsCell{f} = stats;
    fprintf('%-14s p = %.4g\n',FeatureNames{f},p);
end

% Benjamini-Hochberg FDR correction across features
[pSorted, sortIdx] = sort(pRaw);
m = nFeatures;
qSorted = pSorted .* m ./ (1:m)';
qSorted = min(1,qSorted);
for i = m-1:-1:1
    qSorted(i) = min(qSorted(i),qSorted(i+1));
end
qVals = nan(size(qSorted));
qVals(sortIdx) = qSorted;

for f = 1:nFeatures
    fprintf('%-14s p=%.4g q(FDR)=%.4g\n',FeatureNames{f},pRaw(f),qVals(f));
end

RobustFeatures = find(qVals > alpha);
disp('Subject-Independent Features (q > 0.05):')
disp(FeatureNames(RobustFeatures))

% Post-hoc for significant features (Tukey HSD) — suppressed plots
for f = 1:nFeatures
    if qVals(f) <= alpha
        % Run multcompare but do not display plots; print significant pairs
        [c,~,~,gnames] = multcompare(statsCell{f},'Display','off');
        sig = c(c(:,6) < alpha,:);
        if isempty(sig)
            fprintf('No significant pairwise differences (Tukey) for %s\n',FeatureNames{f});
        else
            fprintf('Significant Tukey pairs for %s:\n',FeatureNames{f});
            for r = 1:size(sig,1)
                g1 = gnames{sig(r,1)};
                g2 = gnames{sig(r,2)};
                pval = sig(r,6);
                fprintf('  %s vs %s  p=%.4g\n',g1,g2,pval);
            end
        end
    end
end

%% =====================================================
%% PCA — POPULATION CLUSTERING
%% =====================================================

X = zscore(AllData);

[coeff,score,~,~,explained] = pca(X);

figure;
gscatter(score(:,1),score(:,2),Labels)
xlabel('PC1')
ylabel('PC2')
title('PCA Separation Across Patients')
grid on

figure;
pareto(explained)
title('Variance Explained')

%% =====================================================
%% MUSCLE SYNERGY VISUALIZATION (COMBINED)
%% =====================================================
% Aggregate mean feature patterns across patients into a single heatmap
SynergyMat = nan(nSubjects,nFeatures);
for s = 1:nSubjects
    trials = Features{s};
    temp = [];
    for t = 1:length(trials)
        temp = [temp; trials{t}];
    end
    temp = temp(~any(isnan(temp),2),:);
    if isempty(temp)
        SynergyMat(s,:) = nan(1,nFeatures);
    else
        SynergyMat(s,:) = mean(temp,1);
    end
end

figure('Name','Mean Feature Pattern per Patient','NumberTitle','off');
imagesc(SynergyMat);
colorbar;
xlabel('Features');
ylabel('Patients');
yticks(1:nSubjects);
yticklabels(arrayfun(@(x) sprintf('P%d',x),1:nSubjects,'UniformOutput',false));
xticks(1:nFeatures);
xticklabels(FeatureNames);
title('Mean Feature Pattern per Patient');


 