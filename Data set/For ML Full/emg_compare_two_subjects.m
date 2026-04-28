clc;
clear;
close all;

%% ===============================
%% PARAMETERS
%% ===============================

Fs = 2000;
window_ms = 200;
win = round(Fs*window_ms/1000);
overlap = round(win/2);

nChannels = 12;

FeatureNames = {'RMS','MAV','WL','ZC','SSC','WAMP',...
                'MNF','MDF','Entropy','WaveletEnergy'};

nFeatures = length(FeatureNames);

%% ===============================
%% SUBJECT FILES
%% ===============================

subject1_files = {
    'A2_Ball_high_t1.mat'
    'A2_Ball_high_t2.mat'
    'A2_Ball_high_t3.mat'
    'A2_Ball_high_t4.mat'
    'A2_Ball_high_t5.mat'
};

subject2_files = {
    'A3_Ball_high_t1.mat'
    'A3_Ball_high_t2.mat'
    'A3_Ball_high_t3.mat'
    'A3_Ball_high_t4.mat'
    'A3_Ball_high_t5.mat'
};

subjects = {subject1_files, subject2_files};

nSubjects = length(subjects);
nTrials = 5;

%% ===============================
%% FILTER DESIGN
%% ===============================

[b,a] = butter(4,[20 450]/(Fs/2),'bandpass');

%% ===============================
%% FEATURE STORAGE
%% ===============================

Features = zeros(nSubjects,nTrials,nChannels,nFeatures);

%% ===============================
%% MAIN PROCESSING LOOP
%% ===============================

for s = 1:nSubjects

    trial_files = subjects{s};

    for t = 1:nTrials

        %% LOAD DATA
        data = load(trial_files{t});
        vars = fieldnames(data);
        EMG = data.(vars{1});

        %% Ensure samples × channels
        [r,c] = size(EMG);

        if r == nChannels && c ~= nChannels
            EMG = EMG';
        end

        if size(EMG,2) ~= nChannels
            error('File %s does not contain %d channels',trial_files{t},nChannels);
        end

        %% ===============================
        %% CHANNEL LOOP
        %% ===============================

        for ch = 1:nChannels

            raw_signal = double(EMG(:,ch));

            %% CLEAN SIGNAL
            raw_signal(~isfinite(raw_signal)) = 0;
            raw_signal = raw_signal(:);

            %% BANDPASS FILTER ONLY
            if length(raw_signal) > 24
                signal_filt = filtfilt(b,a,raw_signal);
            else
                warning('Trial %d Channel %d too short',t,ch);
                continue
            end

            %% RECTIFIED VERSION (FOR TIME FEATURES)
            signal_rect = abs(signal_filt);

            idx = 1;
            feat_temp = [];

            %% ===============================
            %% WINDOWING
            %% ===============================

            while idx+win-1 <= length(signal_filt)

                seg_freq = signal_filt(idx:idx+win-1); % NON-RECTIFIED
                seg_time = signal_rect(idx:idx+win-1); % RECTIFIED

                %% ---------- TIME FEATURES ----------
                RMS = sqrt(mean(seg_time.^2));
                MAV = mean(seg_time);
                WL  = sum(abs(diff(seg_time)));

                thresh = 0.01*max(seg_time);

                ZC = sum(abs(diff(seg_freq>0)));

                SSC = sum((seg_time(2:end-1)-seg_time(1:end-2)).* ...
                          (seg_time(2:end-1)-seg_time(3:end)) > thresh);

                WAMP = sum(abs(diff(seg_time)) > thresh);

                %% ---------- FREQUENCY FEATURES (FIXED) ----------
                N = length(seg_freq);
                f = (0:N-1)*(Fs/N);

                Y = abs(fft(seg_freq));
                P = Y.^2 + eps;

                MNF = sum(f'.*P)/sum(P);
                MDF = f(find(cumsum(P)>=sum(P)/2,1));

                %% ---------- ENTROPY ----------
                p = seg_time/sum(seg_time+eps);
                Entropy = -sum(p.*log2(p+eps));

                %% ---------- WAVELET ENERGY ----------
                [cfs,~] = wavedec(seg_time,4,'db4');
                WaveletEnergy = sum(cfs.^2);

                feat_temp = [feat_temp;
                    RMS MAV WL ZC SSC WAMP MNF MDF Entropy WaveletEnergy];

                idx = idx + (win-overlap);
            end

            %% AVERAGE FEATURES PER TRIAL
            if ~isempty(feat_temp)
                Features(s,t,ch,:) = mean(feat_temp,1);
            end

        end
    end
end

disp('Feature extraction complete');

%% ===============================
%% SUBJECT COMPARISON
%% ===============================

SubjectMean = squeeze(mean(mean(Features,3),2));

figure;
bar(SubjectMean')
set(gca,'XTickLabel',FeatureNames)
legend('Patient 1','Patient 2')
title('Feature Comparison Between Patients')
ylabel('Feature Value')
grid on

%% ===============================
%% CHANNEL ACTIVATION MAPS
%% ===============================

Sub1 = squeeze(mean(Features(1,:,:,:),2));
Sub2 = squeeze(mean(Features(2,:,:,:),2));

figure;

subplot(1,2,1)
imagesc(Sub1)
colorbar
title('Patient 1 Muscle Activation')
xlabel('Features')
ylabel('Channels')

subplot(1,2,2)
imagesc(Sub2)
colorbar
title('Patient 2 Muscle Activation')
xlabel('Features')
ylabel('Channels')

%% ===============================
%% STATISTICAL COMPARISON
%% ===============================

disp('--- Statistical Comparison ---')

for f = 1:nFeatures

    P1 = reshape(Features(1,:,:,f),[],1);
    P2 = reshape(Features(2,:,:,f),[],1);

    [~,p] = ttest2(P1,P2);

    fprintf('%s  p = %.4f\n',FeatureNames{f},p);
end

%% ===============================
%% PCA ANALYSIS
%% ===============================

X1 = reshape(Features(1,:,:,:),[],nFeatures);
X2 = reshape(Features(2,:,:,:),[],nFeatures);

X = [X1; X2];

labels = [ones(size(X1,1),1);
          2*ones(size(X2,1),1)];

X = zscore(X);

[coeff,score,~,~,explained] = pca(X);

figure;
gscatter(score(:,1),score(:,2),labels)
xlabel('PC1')
ylabel('PC2')
title('PCA Separation Between Patients')
grid on

figure;
pareto(explained)
title('Variance Explained')