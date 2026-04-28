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

gestures = {'Ball','LRMI'};
forces   = {'high','med','low'};

FeatureNames = {'RMS','MAV','WL','ZC','MNF'};
nFeatures = length(FeatureNames);

MAX_CHANNELS_USED = 8;

%% =====================================================
%% EXCLUDED SUBJECTS
%% =====================================================

excludedSubjects = {'A4'};

%% =====================================================
%% BANDPASS FILTER
%% =====================================================

[b,a] = butter(4,[20 450]/(Fs/2),'bandpass');

%% =====================================================
%% FIND FILES
%% =====================================================

files = dir('A*_*.mat');

Meta = struct();

%% =====================================================
%% BUILD META STRUCTURE (NO FIXED TRIAL LIMIT)
%% =====================================================

for i = 1:length(files)

    fname = files(i).name;

    tok = regexp(fname,...
        'A(\d+)_(\w+)_(\w+)_t(\d+)\.mat','tokens');

    if isempty(tok)
        continue
    end

    tok = tok{1};

    subjID = ['A' tok{1}];

    if ismember(subjID,excludedSubjects)
        continue
    end

    gesture = tok{2};
    force   = tok{3};
    trial   = str2double(tok{4});

    if ~isfield(Meta,subjID)
        Meta.(subjID)=struct();
    end

    if ~isfield(Meta.(subjID),gesture)
        Meta.(subjID).(gesture)=struct();
    end

    if ~isfield(Meta.(subjID).(gesture),force)
        Meta.(subjID).(gesture).(force)={};
    end

    Meta.(subjID).(gesture).(force){trial}=fname;
end

subjects = fieldnames(Meta);

%% =====================================================
%% STORAGE
%% =====================================================

Xtrain=[];
Xtest=[];

Ygesture_train=[];
Yforce_train=[];
Ysubject_train=[];

Ygesture_test=[];
Yforce_test=[];
Ysubject_test=[];

%% =====================================================
%% FEATURE EXTRACTION
%% =====================================================

for s=1:length(subjects)

    subjID=subjects{s};
    subjNum=str2double(subjID(2:end));

    fprintf('\nProcessing %s\n',subjID);

    for g=1:length(gestures)

        gesture=gestures{g};

        if ~isfield(Meta.(subjID),gesture)
            continue
        end

        for f=1:length(forces)

            force=forces{f};

            if ~isfield(Meta.(subjID).(gesture),force)
                continue
            end

            trials=Meta.(subjID).(gesture).(force);

            valid_trials=find(~cellfun(@isempty,trials));

            %% IMPORTANT: FLEXIBLE TRIAL HANDLING
            if length(valid_trials) < 2
                fprintf('  Skipped (not enough trials)\n');
                continue
            end

            %% LAST AVAILABLE TRIAL = TEST
            testTrial = valid_trials(end);

            for t=valid_trials

                fname=trials{t};
                fprintf('  %s\n',fname);

                %% LOAD
                D=load(fname);
                vars=fieldnames(D);
                EMG=double(D.(vars{1}));

                if size(EMG,1)<size(EMG,2)
                    EMG=EMG';
                end

                if size(EMG,2)<MAX_CHANNELS_USED
                    fprintf('    skipped (<8 channels)\n');
                    continue
                end

                EMG=EMG(:,1:MAX_CHANNELS_USED);

                EMG=filtfilt(b,a,EMG);

                idx=1;

                while idx+win-1<=size(EMG,1)

                    seg=EMG(idx:idx+win-1,:);

                    feature_vector=zeros(1,...
                        MAX_CHANNELS_USED*nFeatures);

                    for ch=1:MAX_CHANNELS_USED

                        x=seg(:,ch);
                        x(~isfinite(x))=0;
                        x=x-mean(x);

                        RMS=sqrt(mean(x.^2));
                        MAV=mean(abs(x));
                        WL=sum(abs(diff(x)));
                        ZC=sum(abs(diff(x>0)));

                        N=length(x);
                        faxis=(0:N-1)*(Fs/N);
                        P=abs(fft(x)).^2+eps;

                        MNF=sum(faxis'.*P)/sum(P);

                        feats=[RMS MAV WL ZC MNF];

                        startIdx=(ch-1)*nFeatures+1;

                        feature_vector(startIdx:...
                            startIdx+nFeatures-1)=feats;
                    end

                    gestureLabel=g;
                    forceLabel=f;
                    subjectLabel=subjNum;

                    if t==testTrial

                        Xtest=[Xtest;feature_vector];
                        Ygesture_test=[Ygesture_test;gestureLabel];
                        Yforce_test=[Yforce_test;forceLabel];
                        Ysubject_test=[Ysubject_test;subjectLabel];

                    else

                        Xtrain=[Xtrain;feature_vector];
                        Ygesture_train=[Ygesture_train;gestureLabel];
                        Yforce_train=[Yforce_train;forceLabel];
                        Ysubject_train=[Ysubject_train;subjectLabel];

                    end

                    idx=idx+(win-overlap);
                end
            end
        end
    end
end

%% =====================================================
%% NORMALIZATION
%% =====================================================

mu=mean(Xtrain);
sigma=std(Xtrain)+eps;

Xtrain=(Xtrain-mu)./sigma;
Xtest =(Xtest-mu)./sigma;

%% =====================================================
%% SAVE
%% =====================================================

save('LDA_TrainingData_Flexible.mat',...
    'Xtrain',...
    'Ygesture_train',...
    'Yforce_train',...
    'Ysubject_train',...
    'FeatureNames',...
    'MAX_CHANNELS_USED');

save('LDA_TestData_Flexible.mat',...
    'Xtest',...
    'Ygesture_test',...
    'Yforce_test',...
    'Ysubject_test');

fprintf('\n======================================\n');
fprintf('FLEXIBLE TRAIN/TEST DATASET CREATED\n');
fprintf('Channels used : 8\n');
fprintf('Trials dynamic (auto-detected)\n');
fprintf('Patient A4 excluded\n');
fprintf('======================================\n');