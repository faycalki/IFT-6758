---
layout: post
title: "Milestone 2"
part: "Part-5"
---
## Question 5: Advanced Models

We evaluated the models using the same four figures as in Part 3:

1. ROC curve / AUC
2. Goal rate vs. probability percentile
3. Cumulative proportion of goals vs. probability percentile
4. Reliability curve

**Models:** XGBoost classifier

**Dataset:** Final Dataset generated from Part-4 Feature Engineering II

### 5.1 XGBoost baseline: distance and angle

We trained an XGBoost classifier using only shot distance and shot angle. This provides a comparison with the Logistic Regression baseline from Part 3.

**Training and validation setup:** Training data includes seasons before 2022–2023, while the 2022–2023 season is reserved for validation(the 2023-2024 season stays untouched for Part 7). 

**Target:** is_goal, a binary variable where 1 indicates a goal and 0 indicates no goal.

**Features:** shot_distance and shot_angle.

**Preprocessing:** Rows with missing feature or target values are removed using dropna(). The target is converted to integer type.

**XGBoost Settings:** XGBoost is used for binary classification. Key settings typically include objective="binary:logistic", eval_metric="auc", n_estimators=100, max_depth=3, learning_rate=0.1, subsample=0.8, and colsample_bytree=0.8,tree_method="hist",random_state=42 and n_jobs=2.

**Results:** ROC_AUC= 0.69708, accuracy=0.9279, precision=0 and recall=0
the roc_auc of Logistic Regression baseline model was 0.70848 which seems higher than my model but in therms of accuracythis model perform more than 0.90296 accuracy of Logistic Regression baseline model.

Figure:ROC curve

<img width="613" height="470" alt="Q1-ROC curve" src="https://github.com/user-attachments/assets/4b165a51-35fb-483b-af45-4e578a7b79ff" />

Figure:Goal Rate vs Probability Percentile curve

<img width="622" height="470" alt="Q-1 Goal Rate vs Probability Percentile curve" src="https://github.com/user-attachments/assets/8d9d2675-96e5-4faa-8472-505e9bc6b04b" />

Figure:Cumulative proportion of goals vs probability percentile

<img width="613" height="470" alt="Q1-Cumulative proportion of goals vs probability percentile" src="https://github.com/user-attachments/assets/b31c1599-f93e-44c4-a66c-e9f125c00354" />

Figure: Reliability curve

<img width="613" height="470" alt="Q1-Reliability curve" src="https://github.com/user-attachments/assets/437feb6b-f0b5-417c-84bc-40a1b239daf9" />

**W&B experiment:** [https://forge.coreweave.com/wandb/faycal-kilali-university-of-montreal/IFT6758-2026-B03/runs/0fsjoik9?nw=nwusernirmitmukeshkumarrathod]( https://forge.coreweave.com/wandb/faycal-kilali-university-of-montreal/IFT6758-2026-B03/runs/0fsjoik9?nw=nwusernirmitmukeshkumarrathod ) 

**Model registry:** [Open registered tuned model](TODO_WANDB_MODEL_REGISTRY_URL)

### 5.2 XGBoost with all engineered features and hyperparameter tuning

Next, We trained XGBoost using all features from Part 4 and performed hyperparameter tuning.

**Setup**

Hyperparameter tuning was performed using RandomizedSearchCV with an XGBoost classifier.

Search method: RandomizedSearchCV
Cross-validation: 3-fold StratifiedKFold with shuffling and random_state=42
Tuning sample: A stratified sample of up to 100,000 observations was selected from the training dataset.
Search space:
- n_estimators: [100, 200, 300]
- max_depth: [3, 4, 5]
- learning_rate: [0.03, 0.05, 0.1]
- subsample: [0.8, 1.0]
- colsample_bytree: [0.8, 1.0]
Scoring metric: ROC-AUC, selected to evaluate the model's ability to distinguish between goal and non-goal shots despite class imbalance.
Number of trials: 8 randomly selected hyperparameter combinations.

The preprocessing steps and XGBoost classifier were combined in a Pipeline to ensure consistent preprocessing during cross-validation.

The 2022–2023 season was kept completely separate from hyperparameter tuning. Only earlier seasons were used for tuning, while the 2022–2023 data was reserved for final model evaluation.

**Hyperparameter selection:** 
The best hyperparameter configuration was selected based on the highest mean cross-validation ROC-AUC across the three folds. The selected configuration was retrieved using search_q2.best_params_, and its corresponding performance was obtained using search_q2.best_score_. The best model was subsequently retrained on the complete training dataset before evaluating it on the held-out validation season.
Best parameters:{'classifier__subsample': 1.0, 'classifier__n_estimators': 300, 'classifier__max_depth': 4, 'classifier__learning_rate': 0.05, 'classifier__colsample_bytree': 1.0}
Best CV ROC-AUC: 0.7780383813648518

Figure: Hyperparameter tuning

<img width="989" height="590" alt="Q2 XGBoost Hyperparameter tuning" src="https://github.com/user-attachments/assets/541f9618-ceb7-457c-ab2c-ee90294e8aee" />

**Best model results:** ROC-AUC: 0.7565644272784905, Accuracy: 0.9292022348565531, Precision: 0.6259904912836767, Recall: 0.04488126349278491
The tuned Q2 XGBoost model achieved a ROC-AUC of 0.7566, compared with 0.6971 for the Q1 distance-and-angle baseline. This represents an improvement of approximately 0.0595 in ROC-AUC, indicating that the additional features and hyperparameter tuning improved the model's ability to distinguish goals from non-goals.

Figure: ROC curve

<img width="613" height="470" alt="Q2 ROC curve" src="https://github.com/user-attachments/assets/c995dc38-5a15-476d-ab56-9629bd0372d1" />

Figure: Goal rate vs probability percentile

<img width="622" height="470" alt="Q2 Goal rate vs probability percentile" src="https://github.com/user-attachments/assets/050fa414-fa5c-4ec7-8f01-3e7c6e9fc569" />

Figure: Q2 Cumulative proportion of goals vs probability percentile

<img width="613" height="470" alt="Q2 Cumulative proportion of goals vs probability percentile" src="https://github.com/user-attachments/assets/2b7199e0-be57-4942-bfb6-7361a6de9524" />

Figure: Reliability curve

<img width="613" height="470" alt="Q2 Reliability curve" src="https://github.com/user-attachments/assets/a49e3a82-c029-49fd-a014-93d21b78ac7c" />

**W&B experiment:** [https://wandb.ai/faycal-kilali-university-of-montreal/IFT6758-2026-B03/runs/1q2kc0ec](https://wandb.ai/faycal-kilali-university-of-montreal/IFT6758-2026-B03/runs/1q2kc0ec)

**Model registry:** [Open registered tuned model](TODO_WANDB_MODEL_REGISTRY_URL)

### 5.3 Feature selection and interpretation

We experimented with different feature-selection techniques, compared their performance using cross-validation, and selected the best-performing feature subset for the final Q3 model.The methods we tried were:

- **Method 1:**Feature correlation analysis

Figure: Correlation Matrix

<img width="1145" height="989" alt="Q3 Feature Correlation Analysis" src="https://github.com/user-attachments/assets/291d2d7e-ad82-496e-93e2-e61f025c915f" />


We first calculated the Pearson correlation matrix for all numerical features in the training dataset. The correlation matrix was visualized as a heatmap to identify highly correlated features.

We used an absolute correlation threshold of 0.80 to identify potentially redundant numerical features. To decide which feature to retain, we ranked the features using their aggregated XGBoost importance scores. Features with higher importance were considered first, and a feature was retained only if its correlation with previously selected features did not exceed the threshold.
Categorical features, including shot_type and last_event_type, were preserved.
This method resulted in a subset of 15 features, achieving a mean cross-validation ROC-AUC of 0.779023.

- **Method 2:**XGBoost feature importance

Figure: Feature Importance

<img width="1920" height="403" alt="Q3 Feature Importance" src="https://github.com/user-attachments/assets/f9dab530-a401-4351-b198-f2f94a407f2c" />


We trained an XGBoost classifier using all 18 original features. Numerical features were imputed using the median, while categorical features were imputed using the most frequent category and one-hot encoded. After training, We extracted the model's built-in feature importance scores. Since categorical features can generate multiple encoded columns, I grouped their importance scores by their original feature names and summed them to obtain an overall importance score for each original feature.
The resulted output showed that opposing_skaters was the most important feature, followed by shot_type, shot_distance, and rebound. This indicates that the model relies strongly on game context, shot characteristics, and shot location.
The lowest importance scores were observed for last_x, last_y, friendly_skaters, and distance_from_last. These features contributed relatively little according to the trained model's importance measure.
Based on this ranking, We selected the top 10 original features. Together, these features account for approximately 90.2% of the total grouped XGBoost importance.

- **Method 3:**SHAP-Based Feature Selection

Figure: SHAP-Based Feature Selection

<img width="989" height="690" alt="Q3 Shap Features Importance" src="https://github.com/user-attachments/assets/ab71e922-b8fb-4db3-b99e-f1c6291d712e" />


We also used SHAP (SHapley Additive exPlanations) to understand the contribution of individual features to the model's predictions. We used shap TreeExplainer to calculate SHAP values for the trained XGBoost model. For each encoded feature, We calculated the mean absolute SHAP value across the training observations. We then grouped the encoded features by their original feature names and summed their importance scores. The top 10 original features with the highest aggregated SHAP importance were selected.This approach provided an interpretation-based feature-selection strategy by identifying the features with the greatest average contribution to the model's predictions.

The SHAP-selected subset achieved a mean cross-validation ROC-AUC of 0.779525.

- **Method 4:** SelectKBest – ANOVA F-test

Figure: SelectKBest features

<img width="1920" height="77" alt="Q3 Select k best features" src="https://github.com/user-attachments/assets/b8886685-7ae2-483c-bd06-6069cf71e0d4" />


We applied SelectKBest with the ANOVA F-test (f_classif) to evaluate the statistical relationship between individual encoded features and the target variable, is_goal. Each feature received an F-score, and the eight highest-scoring encoded features were selected. Their scores were then grouped by original feature name, and the top eight original features were retained.

This method achieved a mean cross-validation ROC-AUC of 0.658555.

Its performance was considerably lower than the other approaches. This suggests that selecting features based on their individual statistical relationships with the target did not capture all the useful predictive information available to the XGBoost model.

- **Method 5:**SelectFromModel – Model-Based Selection

We also applied scikit-learn's SelectFromModel using the trained XGBoost classifier. The selection threshold was set to the median feature importance. Therefore, encoded features with importance scores above the median were retained. The selected encoded features were then mapped back to their original feature names.

This approach selected 12 original features and achieved a mean cross-validation ROC-AUC of 0.779594.

Its performance was almost identical to the XGBoost importance and SHAP approaches, indicating that model-based feature selection can reduce the number of input features while maintaining predictive performance.

**Comparison of Feature-Selection Strategies**

To compare the different approaches, We evaluated each candidate feature subset using three-fold stratified cross-validation.

We used the same XGBoost configuration for each experiment: Number of estimators: 200, Maximum tree depth: 4, Learning rate: 0.05, Subsample: 0.8, Column sampling: 0.8, Evaluation metric: ROC-AUC, Cross-validation: 3-fold StratifiedKFold, Random state: 42

The mean and standard deviation of ROC-AUC were calculated across the three folds.

Figure:<img width="1089" height="690" alt="Q3 Feature Selection Comparison" src="https://github.com/user-attachments/assets/0e7271cf-d04c-4261-8feb-457e272fc5be" />


The results show that XGBoost importance achieved the highest mean cross-validation ROC-AUC of 0.779637 while using only 10 features, compared with the original 18 features.

The difference between the XGBoost importance method and the all-feature baseline was small but positive:Q2 baseline: 0.779378, XGBoost importance: 0.779637, Improvement: 0.000259

The final selection reduced the number of input features by approximately 44.4%. SHAP and SelectFromModel also performed very similarly to the baseline, while SelectKBest performed considerably worse.

**Final Selected Features** 

Based on the cross-validation comparison, We selected the XGBoost importance method as the final feature-selection strategy.

**Final Q3 Validation Results**

After selecting the 10 features, We evaluated the final Q3 model on the held-out 2022–23 season.

Figure: Q2 vs Q3

<img width="1920" height="133" alt="Q3 comparison" src="https://github.com/user-attachments/assets/5215bfe7-a625-44ad-93b9-0ee66783a337" />

The model correctly classified 96,763 non-goal events and 3,863 goal events. It also produced 16,502 false positives and missed 4,938 actual goals. The final classification threshold was 0.131988, rather than the default 0.5. This lower threshold increased the number of predicted goals, improving recall at the expense of precision. The out-of-fold threshold evaluation produced a precision of 0.22966, recall of 0.40410, and F1-score of 0.29287. On the held-out validation season, recall increased to 0.43893, while precision was 0.18969.

**Q2 and Q3 Comparison**

To make the comparison between Q2 and Q3 more informative, we evaluated both models using the same validation observations and calculated their metrics at a common classification threshold of 0.1. We also evaluated Q3 using its selected classification threshold, best_threshold_q3, which was approximately 0.131988.
This produced three comparison configurations:

Q2 (threshold 0.1): The original Q2 model evaluated using a threshold of 0.1.

Q3 (threshold 0.1): The feature-selected Q3 model evaluated using the same threshold.

Q3 (selected threshold): The Q3 model evaluated using its selected threshold.

For each configuration, We calculated ROC-AUC, log loss, accuracy, precision, recall, and F1-score.ROC-AUC and log loss are calculated from predicted probabilities and do not depend on the classification threshold. Accuracy, precision, recall, and F1-score depend on the threshold used to convert probabilities into class predictions.Using the same threshold of 0.1 for Q2 and Q3 provides a more direct comparison of their classification performance. The selected-threshold Q3 results additionally show the effect of threshold optimization on the precision–recall trade-off.

Figure: Calibration curve

<img width="690" height="490" alt="Q3 Calibration curve" src="https://github.com/user-attachments/assets/2650725f-290f-4c53-88c4-3888479a3845" />

Figure: Precision Recall curve

<img width="690" height="490" alt="Q3 Precision Recall curve" src="https://github.com/user-attachments/assets/c5022b10-72a4-4fd5-96f0-feafdefb36d7" />

Figure: ROC Curve

<img width="690" height="490" alt="Q3 ROC Curve" src="https://github.com/user-attachments/assets/bf58ca32-a361-44c9-9296-4ae860f7d6b9" />


**W&B experiment:** [https://wandb.ai/faycal-kilali-university-of-montreal/IFT6758-2026-B03/runs/9zn150rz](https://wandb.ai/faycal-kilali-university-of-montreal/IFT6758-2026-B03/runs/9zn150rz)

**Model registry:**

