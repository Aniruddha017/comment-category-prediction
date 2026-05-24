# Comment Category Prediction Challenge

## Overview
This project tackles the Kaggle "comment-category-prediction-challenge" using classical ML plus text modeling. The goal is to classify each comment into one of four labels (0-3) using a mix of raw text and structured metadata.

## Dataset Description

### Data Files
The dataset consists of the following files:

- [train.csv]: The training set, including the target variable `label` along with all feature columns.
- [test.csv]: The test set, containing the same feature columns but excluding the target variable `label`.
- [Sample.csv]: A sample submission file provided in the correct format for competition submissions.

### Column Descriptions

- `comment`: The raw text content of the comment.
- `created_date`: The date and time when the comment was posted.
- `post_id`: A unique identifier linking the comment to a discussion thread or parent post.
- `emoticon_1`: Indicator for the presence of symbols from the first internal emoticon group.
- `emoticon_2`: Indicator for the presence of symbols from the second internal emoticon group.
- `emoticon_3`: Indicator for the presence of symbols from the third internal emoticon group.
- `upvote`: Number of positive reactions received by the comment.
- `downvote`: Number of negative reactions received by the comment.
- `if_1`: Internal feature one that is hidden by the platform.
- `if_2`: Internal feature two that is hidden by the platform.
- `race`: Indicator showing whether the system detected references to a specific group identity.
- `religion`: Indicator showing whether the system detected references to a belief-related topic.
- `gender`: Indicator showing whether the system detected references to a gender-related topic.
- `disability`: Indicator showing whether the system detected references to an ability-related topic.
- `label`: The final category assigned to the comment by the platform (target variable). This variable can take four distinct values, each corresponding to a different internal handling category.

## EDA Highlights
- No duplicate rows detected in training data.
- High missingness in demographic features (race, religion, gender) with strong overlap.
- One missing comment value.

## Feature Engineering
- Timestamp features from created_date:
  - is_weekend, is_night, hour_bin
  - hour_sin and hour_cos to preserve cyclic time structure
- vote_ratio to reduce skew from raw vote counts
- Basic text cleanup (lowercase, normalize whitespace)
- Missing values in categorical features imputed as NONE.
  - Merging NaN with literal "none" reduced macro F1 (0.8243 to 0.8186), so kept separate.
- Scaling numeric features reduced macro F1, so no scaler used.

## Preprocessing
- ColumnTransformer combining:
  - TF-IDF on text
  - Numeric features (passthrough)
  - Categorical features (SimpleImputer + OneHotEncoder)

## Models and Results (Holdout Macro F1)
Holdout split: 25% stratified validation.

| Model | Macro F1 |
| --- | --- |
| SGDClassifier (hinge) | 0.8189 |
| Logistic Regression | 0.8144 |
| Linear SVC | 0.8175 |
| LightGBM | 0.7975 |

## Hyperparameter Tuning
Two-phase RandomizedSearchCV:
1. TF-IDF tuning (word and char n-grams, max_features, min_df)
   - Best CV macro F1: 0.817457
   - Holdout macro F1 with best TF-IDF config: 0.824996
2. SGDClassifier tuning (loss, penalty, alpha, l1_ratio, max_iter, tol)
   - Final macro F1 improved from 0.8243 to 0.8259

## Final Submission Approach
- Stacking architecture:
  - Base text-only models: SGDClassifier, ComplementNB, LinearSVC, Logistic Regression, RidgeClassifier
  - Out-of-fold probabilities (5-fold CV) used as meta-features
  - Meta-model: LightGBM combining OOF probabilities + engineered metadata
- Threshold optimization:
  - Nelder-Mead search to maximize macro F1 on OOF predictions
  - Apply optimized class weights to test probabilities
- Output: submission.csv

## How to Run
1. Open the notebook: 23f2001083-notebook-t12026 (21).ipynb
2. Update data paths if running locally (Kaggle paths are in the notebook).
3. Run cells top to bottom.

## Dependencies
- Python 3.x
- numpy, pandas, scipy
- scikit-learn
- lightgbm
- matplotlib, seaborn

