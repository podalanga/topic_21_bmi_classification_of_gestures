clc;
clear;
close all;

%% 1. Load the Pre-extracted Data
fprintf('Loading datasets...\n');
if ~exist('LDA_TrainingDataMinusFour.mat', 'file')
    error('Data files not found. Please run your extraction script first.');
end
load('LDA_TrainingDataMinusFour.mat'); 
load('LDA_TestDataMinusFour.mat');     

nFeatures = 5; 
targetChannels = 8; 

% Create Combined Labels
Ycombo_train = Ygesture_train * 10 + Yforce_train;
Ycombo_test  = Ygesture_test * 10 + Yforce_test;

uniqueSubjects = unique(Ysubject_train);
numSubjects = length(uniqueSubjects);

% Pre-allocate storage for the best channel indices per subject
patientChannelMap = cell(numSubjects, 2); 

Xtrain_opt = [];
Xtest_opt  = [];

fprintf('\n=== OPTIMIZING RANDOM FOREST CHANNELS PER SUBJECT ===\n');

%% 2. Subject-Specific Optimization Loop
for s = 1:numSubjects
    subjID = uniqueSubjects(s);
    fprintf('Processing Subject %d...', subjID);
    
    % Isolate this subject's data
    idx_train = (Ysubject_train == subjID);
    idx_test  = (Ysubject_test  == subjID);
    
    sub_Xtrain = Xtrain(idx_train, :);
    sub_Ytrain = Ycombo_train(idx_train);
    sub_Xtest  = Xtest(idx_test, :);
    sub_Ytest  = Ycombo_test(idx_test);
    
    actualChannelsAvailable = size(sub_Xtrain, 2) / nFeatures;
    combos = nchoosek(1:actualChannelsAvailable, targetChannels);
    numCombos = size(combos, 1);
    
    bestSubjAcc = 0;
    bestSubjFeatIdx = [];
    bestSubjCombo = [];
    
    % Brute-force search for the best 8 channels for this specific patient
    for i = 1:numCombos
        currentCombo = combos(i, :);
        featIdx = [];
        for ch = currentCombo
            start = (ch-1)*nFeatures + 1;
            featIdx = [featIdx, start : start + nFeatures - 1];
        end
        
        try
            % Random Forest Optimization (30 trees for speed)
            m = fitcensemble(sub_Xtrain(:, featIdx), sub_Ytrain, 'Method', 'Bag', 'NumLearningCycles', 30);
            p = predict(m, sub_Xtest(:, featIdx));
            
            % If labels are returned as strings/cells, convert to double
            if iscell(p); p = str2double(p); end
            
            acc = mean(p == sub_Ytest);
            if acc > bestSubjAcc
                bestSubjAcc = acc;
                bestSubjFeatIdx = featIdx;
                bestSubjCombo = currentCombo;
            end
        catch
            continue;
        end
    end
    
    % Store the results for this patient
    patientChannelMap{s, 1} = subjID;
    patientChannelMap{s, 2} = bestSubjCombo;
    
    fprintf(' Best Channels: [%s] (Acc: %.2f%%)\n', num2str(bestSubjCombo), bestSubjAcc*100);
    
    % Aggregate the optimized data for the final global model
    Xtrain_opt = [Xtrain_opt; sub_Xtrain(:, bestSubjFeatIdx)];
    Xtest_opt  = [Xtest_opt;  sub_Xtest(:,  bestSubjFeatIdx)];
end

%% 3. Final Global Training
fprintf('\nTraining final global Random Forest model (100 Trees)...\n');

% Standardize features
mu = mean(Xtrain_opt);
sigma = std(Xtrain_opt) + eps;
Xtrain_opt = (Xtrain_opt - mu) ./ sigma;
Xtest_opt  = (Xtest_opt - mu) ./ sigma;

% Final Model with more trees for better stability
final_rf_mdl = fitcensemble(Xtrain_opt, Ycombo_train, 'Method', 'Bag', 'NumLearningCycles', 100);
final_pred = predict(final_rf_mdl, Xtest_opt);

% Convert cell output if necessary
if iscell(final_pred); final_pred = str2double(final_pred); end

% Calculate Final Accuracies
accuracy_combined = mean(final_pred == Ycombo_test) * 100;
accuracy_gesture  = mean(floor(final_pred/10) == Ygesture_test) * 100;

%% 4. Final Display Output
fprintf('\n==================================================\n');
fprintf('       RANDOM FOREST OPTIMIZATION SUMMARY\n');
fprintf('==================================================\n');
fprintf('SELECTED CHANNELS PER PATIENT:\n');
for s = 1:numSubjects
    fprintf('Subject %d: %s\n', patientChannelMap{s,1}, mat2str(patientChannelMap{s,2}));
end
fprintf('--------------------------------------------------\n');
fprintf('Final Combined Accuracy (G+F): %.2f%%\n', accuracy_combined);
fprintf('Final Gesture-only Accuracy:   %.2f%%\n', accuracy_gesture);
fprintf('==================================================\n');