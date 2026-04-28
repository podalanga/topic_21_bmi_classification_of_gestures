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

gestures = {'Ball','Ind','LRMI','Th','ThInd','ThIndMid'};
forces   = {'high','med','low'};

FeatureNames = {'RMS','MAV','WL','ZC','MNF'};
nFeatures = length(FeatureNames);

%% =====================================================
%% EXCLUDED SUBJECTS
%% =====================================================

excludedSubjects = {'A4'};   % <<< PATIENT 4 REMOVED

%% =====================================================
%% BANDPASS FILTER
%% =====================================================

[b,a] = butter(4,[20 450]/(Fs/2),'bandpass');

%% =====================================================
%% FIND ALL FILES
%% =====================================================

files = dir('A*_*.mat');

fprintf('\nTotal files detected: %d\n',length(files));

if isempty(files)
    error('No data files found.');
end

%% =====================================================
%% FIND GLOBAL MAX CHANNEL COUNT
%% =====================================================

maxChannels = 0;

for i = 1:length(files)

    D = load(files(i).name);
    vars = fieldnames(D);

    EMG = double(D.(vars{1}));

    if size(EMG,1) < size(EMG,2)
        EMG = EMG';
    end

    maxChannels = max(maxChannels,size(EMG,2));
end

fprintf('Max channels detected = %d\n',maxChannels);

%% =====================================================
%% BUILD META STRUCTURE
%% =====================================================

Meta = struct();

for i = 1:length(files)

    fname = files(i).name;

    tok = regexp(fname,...
        'A(\d+)_(\w+)_(\w+)_t(\d+)\.mat','tokens');

    if isempty(tok)
        warning(['Skipping file: ' fname]);
        continue
    end

    tok = tok{1};

    subjID = ['A' tok{1}];

    % ---- Skip excluded patients immediately ----
    if ismember(subjID,excludedSubjects)
        continue
    end

    gesture = tok{2};
    force   = tok{3};
    trial   = str2double(tok{4});

    if ~isfield(Meta,subjID)
        Meta.(subjID) = struct();
    end

    if ~isfield(Meta.(subjID),gesture)
        Meta.(subjID).(gesture) = struct();
    end

    if ~isfield(Meta.(subjID).(gesture),force)
        Meta.(subjID).(gesture).(force) = {};
    end

    Meta.(subjID).(gesture).(force){trial} = fname;
end

subjects = fieldnames(Meta);

fprintf('Subjects included:\n');
disp(subjects')

%% =====================================================
%% DATA STORAGE
%% =====================================================

Xtrain = [];
Xtest  = [];

Ygesture_train = [];
Yforce_train   = [];
Ysubject_train = [];

Ygesture_test = [];
Yforce_test   = [];
Ysubject_test = [];

%% =====================================================
%% FEATURE EXTRACTION
%% =====================================================

for s = 1:length(subjects)

    subjID = subjects{s};
    subjNum = str2double(subjID(2:end));

    fprintf('\nProcessing %s\n',subjID);

    for g = 1:length(gestures)

        gesture = gestures{g};

        if ~isfield(Meta.(subjID),gesture)
            continue
        end

        for f = 1:length(forces)

            force = forces{f};

            if ~isfield(Meta.(subjID).(gesture),force)
                continue
            end

            trials = Meta.(subjID).(gesture).(force);

            valid_trials = find(~cellfun(@isempty,trials));

            if isempty(valid_trials)
                continue
            end

            %% LAST TRIAL USED AS TEST
            testTrial = valid_trials(end);

            for t = valid_trials

                fname = trials{t};
                fprintf('  %s\n',fname);

                %% LOAD
                D = load(fname);
                vars = fieldnames(D);
                EMG = double(D.(vars{1}));

                if size(EMG,1) < size(EMG,2)
                    EMG = EMG';
                end

                nChannels = size(EMG,2);

                %% FILTER
                EMG = filtfilt(b,a,EMG);

                idx = 1;

                %% SLIDING WINDOW
                while idx+win-1 <= size(EMG,1)

                    seg = EMG(idx:idx+win-1,:);

                    feature_vector = zeros(1,...
                        maxChannels*nFeatures);

                    %% CHANNEL LOOP
                    for ch = 1:nChannels

                        x = seg(:,ch);
                        x(~isfinite(x)) = 0;
                        x = x - mean(x);

                        RMS = sqrt(mean(x.^2));
                        MAV = mean(abs(x));
                        WL  = sum(abs(diff(x)));
                        ZC  = sum(abs(diff(x>0)));

                        N = length(x);
                        faxis = (0:N-1)*(Fs/N);
                        P = abs(fft(x)).^2 + eps;

                        MNF = sum(faxis'.*P)/sum(P);

                        feats = [RMS MAV WL ZC MNF];

                        startIdx = (ch-1)*nFeatures + 1;

                        feature_vector(startIdx:...
                            startIdx+nFeatures-1) = feats;
                    end

                    %% LABELS
                    gestureLabel = g;
                    forceLabel   = f;
                    subjectLabel = subjNum;

                    %% TRAIN / TEST SPLIT
                    if t == testTrial

                        Xtest = [Xtest; feature_vector];
                        Ygesture_test = [Ygesture_test; gestureLabel];
                        Yforce_test   = [Yforce_test; forceLabel];
                        Ysubject_test = [Ysubject_test; subjectLabel];

                    else

                        Xtrain = [Xtrain; feature_vector];
                        Ygesture_train = [Ygesture_train; gestureLabel];
                        Yforce_train   = [Yforce_train; forceLabel];
                        Ysubject_train = [Ysubject_train; subjectLabel];

                    end

                    idx = idx + (win-overlap);
                end
            end
        end
    end
end

%% =====================================================
%% NORMALIZATION (TRAIN STATISTICS ONLY)
%% =====================================================

fprintf('\nNormalizing datasets...\n');

mu = mean(Xtrain);
sigma = std(Xtrain) + eps;

Xtrain = (Xtrain - mu) ./ sigma;
Xtest  = (Xtest  - mu) ./ sigma;

%% =====================================================
%% SAVE OUTPUT FILES
%% =====================================================

save('RF_TrainingDataAllMinusFour.mat',...
    'Xtrain',...
    'Ygesture_train',...
    'Yforce_train',...
    'Ysubject_train',...
    'FeatureNames',...
    'maxChannels');

save('RF_TestDataAllMinusFour.mat',...
    'Xtest',...
    'Ygesture_test',...
    'Yforce_test',...
    'Ysubject_test');

fprintf('\n======================================\n');
fprintf('TRAIN and TEST datasets CREATED\n');
fprintf('Patient A4 EXCLUDED\n');
fprintf('Ready for RF Machine Learning\n');
fprintf('======================================\n');