clc;
clear;
close all;

%% =====================================================
%% 1. LOAD DATA
%% =====================================================
fprintf('Loading datasets...\n');

if ~exist('LDA_TrainingDataMinusFour.mat', 'file')
    error('Training file missing.');
end

load('LDA_TrainingDataMinusFour.mat'); 
load('LDA_TestDataMinusFour.mat');     

nFeatures = 5;

%% =====================================================
%% 2. COMBINED LABELS (6 gestures × 3 forces)
%% =====================================================
Ycombo_train = Ygesture_train * 10 + Yforce_train;
Ycombo_test  = Ygesture_test  * 10 + Yforce_test;

uniqueSubjects = unique(Ysubject_train);

%% =====================================================
%% 3. FIXED CHANNEL SELECTION (NO OPTIMIZATION)
%% =====================================================
channelMap = containers.Map('KeyType','double','ValueType','any');

channelMap(1) = [1 3 4 5 6 10 11 12];
channelMap(2) = [4 5 6 7 8 9 10 12];
channelMap(3) = [1 3 5 7 8 10 11 12];
channelMap(5) = [1 4 5 6 8 10 11 12];
channelMap(6) = [1 4 5 6 7 9 11 12];
channelMap(7) = [1 2 3 4 6 7 8 9];
channelMap(8) = [4 5 6 7 8 9 10 12];
channelMap(9) = [3 5 6 7 8 10 11 12];

%% =====================================================
%% 4. BUILD FINAL DATASET (Corrected Label Alignment)
%% =====================================================
Xtrain_final = []; Ycombo_train_final = [];
Xtest_final  = []; Ycombo_test_final  = [];
Ygesture_test_final = []; Yforce_test_final = [];

fprintf('\nApplying fixed channel selection and aligning labels...\n');

for s = 1:length(uniqueSubjects)
    subjID = uniqueSubjects(s);

    if ~isKey(channelMap, subjID)
        fprintf('  Skipping Subject %d: No channel map entry.\n', subjID);
        continue;
    end

    selCh = channelMap(subjID);
    
    % Find logical indices for this subject in the ORIGINAL data
    idx_train = (Ysubject_train == subjID);
    idx_test  = (Ysubject_test  == subjID);

    % Extract feature indices for selected 8 channels
    featIdx = [];
    for ch = selCh
        startIdx = (ch-1)*nFeatures + 1;
        featIdx = [featIdx, startIdx:(startIdx+nFeatures-1)];
    end

    % CRITICAL: Filter Features AND Labels simultaneously to keep them aligned
    Xtrain_final = [Xtrain_final; Xtrain(idx_train, featIdx)];
    Ycombo_train_final = [Ycombo_train_final; Ycombo_train(idx_train)];

    Xtest_final  = [Xtest_final;  Xtest(idx_test, featIdx)];
    Ycombo_test_final  = [Ycombo_test_final;  Ycombo_test(idx_test)];
    
    % Store individual labels for detailed accuracy metrics
    Ygesture_test_final = [Ygesture_test_final; Ygesture_test(idx_test)];
    Yforce_test_final   = [Yforce_test_final;   Yforce_test(idx_test)];
end

%% =====================================================
%% 5. NORMALIZATION & TRAINING
%% =====================================================
% Normalize based on the new, filtered training set
mu = mean(Xtrain_final);
sigma = std(Xtrain_final) + eps;
Xtrain_final = (Xtrain_final - mu) ./ sigma;
Xtest_final  = (Xtest_final  - mu) ./ sigma;

% Set seed so your 100 trees are the same every time you run the script
rng(1); 

fprintf('Training Random Forest (100 Trees)...\n');
rf_model = fitcensemble(Xtrain_final, Ycombo_train_final, ...
    'Method', 'Bag', 'NumLearningCycles', 500);

%% =====================================================
%% 6. PREDICTION & FINAL METRICS
%% =====================================================
pred = predict(rf_model, Xtest_final);

% Convert cell array to double if necessary
if iscell(pred); pred = str2double(pred); end

% Calculate Final Accuracies using the ALIGNED test labels
accuracy_combined = mean(pred == Ycombo_test_final) * 100;
accuracy_gesture  = mean(floor(pred/10) == Ygesture_test_final) * 100;
accuracy_force    = mean(mod(pred,10) == Yforce_test_final) * 100;

%% =====================================================
%% 9. FINAL OUTPUT
%% =====================================================
fprintf('\n==================================================\n');
fprintf('        RANDOM FOREST FINAL RESULTS\n');
fprintf('==================================================\n');

fprintf('Combined Accuracy (Gesture + Force): %.2f%%\n', accuracy_combined);
fprintf('Gesture Accuracy: %.2f%%\n', accuracy_gesture);
fprintf('Force Accuracy:    %.2f%%\n', accuracy_force);

fprintf('==================================================\n');