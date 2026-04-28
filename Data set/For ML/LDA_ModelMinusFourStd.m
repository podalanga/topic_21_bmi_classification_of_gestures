
%% 1. Load Data
load LDA_TrainingData_Flexible
load LDA_TestData_Flexible

%% 2. Create Combined Labels (Gesture + Force)
% Formula: GestureID * 10 + ForceID
% e.g., Gesture 2 with Force 3 becomes 23
Ycombo_train = Ygesture_train * 10 + Yforce_train;
Ycombo_test  = Ygesture_test * 10 + Yforce_test;

%% 3. Train and Predict
% Fit Linear Discriminant Analysis model
mdl = fitcdiscr(Xtrain, Ycombo_train);

% Generate predictions on the test set
pred_combo = predict(mdl, Xtest);

%% 4. Calculate Accuracies

% A) Combined Accuracy (Strict: Must get both Gesture and Force correct)
accuracy_combined = mean(pred_combo == Ycombo_test) * 100;

% B) Gesture-Only Accuracy (Lenient: Only cares if the Gesture is correct)
% Use floor(X/10) to extract the tens digit (the Gesture ID)
pred_gesture    = floor(pred_combo / 10);
accuracy_gesture = mean(pred_gesture == Ygesture_test) * 100;

%% 5. Display Results
fprintf('--- LDA Classification Results ---\n');
fprintf('Combined (Gesture + Force) Accuracy: %.2f%%\n', accuracy_combined);
fprintf('Gesture-only Accuracy:               %.2f%%\n', accuracy_gesture);