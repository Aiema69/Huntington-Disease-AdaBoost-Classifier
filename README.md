# Huntington-Disease-AdaBoost-Classifier
A machine learning classification project exploring Huntington’s Disease trends and multi-class categories using clinical, genetic, neurological, and functional data with **AdaBoost** (decision stumps), hyperparameter-tuned variants, and a **Random Forest** comparison model[cite: 7].

## Overview
Huntington’s Disease (HD) is a hereditary neurodegenerative disorder linked to mutations in the HTT gene and progressive motor, cognitive, and functional changes[cite: 7]. This project performs exploratory data analysis (EDA), data cleaning, feature selection to prevent leakage, SMOTE class balancing on the training split, and ensemble classification using **AdaBoost** alongside **Random Forest** for comparison[cite: 7].

## Dataset & Preprocessing
- **Dataset:** Huntington Disease Dataset (`48,536` records across `21` columns in the notebook EDA, including `Patient_ID`, `Category` target classes, demographic attributes, genetic/molecular features, neurological/clinical indicators, and functional features)[cite: 7].
- **Cleaning & Missing Values:** Checked duplicates and missing values (such as missing entries in `Cognitive_Decline`), imputed categorical features using the mode and numerical features using the median, and verified completeness with a missing-values heatmap[cite: 7].
- **Leakage Prevention & Feature Selection:** Removed identifier/sequence fields and dropped highly correlated leakage/redundant columns (`Function`, `Gene/Factor`, `Effect`, `Age_Group`, and `Patient_ID` during modeling) prior to training[cite: 7].
- **Encoding, Scaling & Split:** Applied `LabelEncoder` to categorical variables, standardized numerical features with `StandardScaler`, split data (`60%` train / `40%` test, `14,567` test samples), and applied **SMOTE** on the training set while verifying zero overlap between train and test rows[cite: 7].

## Exploratory Data Analysis & Visualizations
The notebook includes extensive visual and statistical exploration[cite: 7]:
- Target class distribution (countplot and pie chart across `Trans-acting Modifier`, `Primary Cause`, and `Cis-acting Modifier`)[cite: 7]
- Feature summaries, correlations, and heatmaps[cite: 7]
- Histograms, boxplots, scatter plots, violin plots, countplots per feature, KDE plots, 3D scatter plot, density plot, strip plots, and a 2D PCA projection[cite: 7]

## Models & Results
Evaluated across precision, recall, F1-score, accuracy, and support (`14,567` test samples)[cite: 7]:

| Model | Precision | Recall | F1-Score | Accuracy | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AdaBoost Classifier** (`max_depth=1`, `n_estimators=150`, `learning_rate=0.5`) | 0.58 | 0.49 | 0.45 | 0.49 | 14,567 |
| **Hypertuned AdaBoost 1** (`n_estimators=250`, `learning_rate=0.5`, `max_depth=1`) | 0.58 | 0.50 | 0.49 | 0.48 | 14,567 |
| **Hypertuned AdaBoost 2** (`n_estimators=100`, `learning_rate=0.5`, `max_depth=1`) | 0.57 | 0.49 | 0.49 | 0.48 | 14,567 |
| **Hypertuned AdaBoost 3** (`n_estimators=150`, `learning_rate=1.0`, `max_depth=2`) | 0.73 | 0.75 | 0.76 | 0.75 | 14,567 |
| **Random Forest** (`n_estimators=200`, `max_depth=None`) | 0.73 | 0.75 | 0.66 | 0.80 | 14,567 |[cite: 7]

### Key Takeaways
- Removing high-correlation leakage features (such as `Function`) prevented inflated scores and yielded more realistic generalization[cite: 7].
- Deeper/tuned boosting (`Hypertuned AdaBoost 3` with `max_depth=2`, `learning_rate=1.0`) improved accuracy (`0.75`) and F1-score (`0.76`) over shallow stumps, while **Random Forest** achieved `0.80` accuracy in the summary table (`0.73` precision, `0.75` recall, `0.66` F1-score)[cite: 7].
- The notebook also includes confusion matrix analysis, feature importance plots, class probability outputs, and an interactive user input prediction block[cite: 7].

## Limitations & Future Work
- **Limitations:** Linear/shallow decision boundaries can struggle with complex non-linear patterns, noisy clinical/genetic observations can affect boosting, and overlapping class characteristics make separation challenging[cite: 7].
- **Future Work:** Explore polynomial features, dimensionality reduction (such as PCA), and models like Gradient Boosting or Neural Networks while balancing accuracy and interpretability[cite: 7].
