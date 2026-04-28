clc;
clear;
close all;

%% PARAMETERS
Fs = 2000;                     % Sampling frequency
window_ms = 200;               % window size
win = round(Fs*window_ms/1000);
overlap = round(win/2);

trial_files = {
    'A1_Ball_high_t1.mat'
    'A1_Ball_high_t2.mat'
    'A1_Ball_high_t3.mat'
    'A1_Ball_high_t4.mat'
    'A1_Ball_high_t5.mat'
};

nTrials = length(trial_files);
nChannels = 10;

%% FILTER DESIGN
[b,a] = butter(4,[20 450]/(Fs/2),'bandpass');

%% FEATURE STORAGE
FeatureNames = {'RMS','MAV','WL','ZC','SSC','WAMP',...
                'MNF','MDF','Entropy','WaveletEnergy'};

Features = zeros(nTrials,nChannels,length(FeatureNames));

%% ===============================
%% PROCESS EACH TRIAL
%% ===============================

for t = 1:nTrials

    %% LOAD DATA
    data = load(trial_files{t});
    vars = fieldnames(data);
    EMG = data.(vars{1});

    for ch = 1:nChannels

        raw_signal = EMG(:,ch);

        %% STEP 1: BANDPASS FILTER ONLY
        signal_filt = filtfilt(b,a,raw_signal);

        %% RECTIFIED VERSION (FOR TIME FEATURES)
        signal_rect = abs(signal_filt);

        %% STEP 2: WINDOWING
        idx = 1;
        feat_temp = [];

        while idx+win-1 <= length(signal_filt)

            %% Window segments
            seg_freq = signal_filt(idx:idx+win-1);   % NON-RECTIFIED
            seg_time = signal_rect(idx:idx+win-1);   % RECTIFIED

            %% =============================
            %% TIME DOMAIN FEATURES
            %% =============================
            RMS  = sqrt(mean(seg_time.^2));
            MAV  = mean(seg_time);
            WL   = sum(abs(diff(seg_time)));

            thresh = 0.01*max(seg_time);

            % Zero Crossing (use filtered signal)
            ZC = sum(abs(diff(seg_freq>0)));

            % Slope Sign Changes
            SSC = sum( ...
                (seg_time(2:end-1)-seg_time(1:end-2)).* ...
                (seg_time(2:end-1)-seg_time(3:end)) > thresh);

            % Willison Amplitude
            WAMP = sum(abs(diff(seg_time))>thresh);

            %% =============================
            %% FREQUENCY FEATURES (CORRECTED)
            %% =============================
            N = length(seg_freq);
            f = (0:N-1)*(Fs/N);

            Y = abs(fft(seg_freq));
            P = Y.^2;

            MNF = sum(f'.*P)/sum(P);
            MDF = f(find(cumsum(P)>=sum(P)/2,1));

            %% =============================
            %% ENTROPY
            %% =============================
            p = seg_time/sum(seg_time);
            Entropy = -sum(p.*log2(p+eps));

            %% =============================
            %% WAVELET ENERGY
            %% =============================
            [c,l] = wavedec(seg_time,4,'db4');
            WaveletEnergy = sum(c.^2);

            %% Store window features
            feat_temp = [feat_temp;
                RMS MAV WL ZC SSC WAMP MNF MDF Entropy WaveletEnergy];

            idx = idx + (win-overlap);
        end

        %% STEP 4: AVERAGE FEATURES PER TRIAL
        Features(t,ch,:) = mean(feat_temp,1);

    end
end

disp('Feature extraction complete');

%% ===============================
%% TRIAL CONSISTENCY
%% ===============================
mean_features = squeeze(mean(Features,2));
std_features  = squeeze(std(Features,0,2));

figure;
errorbar(mean_features,std_features,'LineWidth',2)
xlabel('Trial')
ylabel('Feature Value')
title('Trial Consistency')
legend(FeatureNames)
grid on

%% ===============================
%% CHANNEL COMPARISON
%% ===============================
channel_mean = squeeze(mean(Features,1));

figure;
imagesc(channel_mean)
colorbar
xlabel('Feature')
ylabel('Channel')
title('Channel Activation Map')
set(gca,'XTick',1:length(FeatureNames),'XTickLabel',FeatureNames)

%% ===============================
%% PCA FOR MUSCLE SYNERGY
%% ===============================
X = reshape(Features,nTrials*nChannels,[]);
X = zscore(X);

[coeff,score,~,~,explained] = pca(X);

figure;
pareto(explained)
xlabel('Principal Component')
ylabel('Variance Explained (%)')
title('Muscle Synergy PCA')