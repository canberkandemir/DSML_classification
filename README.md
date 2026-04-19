# News Article Classification Project (Detailed Report)

## Table of Contents
- [Project Overview](#project-overview)
- [Data Description](#data-description)
- [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
- [Feature Engineering](#feature-engineering)
- [Modeling Approach](#modeling-approach)
- [Evaluation & Results](#evaluation--results)
- [Final Model & Submission](#final-model--submission)
- [Analysis & Insights](#analysis--insights)
- [Reproducibility & Robustness](#reproducibility--robustness)
- [How to Run](#how-to-run)
- [Requirements](#requirements)
- [Author](#author)

---

## Project Overview
This project aims to classify news articles into one of several categories using a robust machine learning pipeline. The process includes:
- Data cleaning and preprocessing
- Exploratory data analysis (EDA)
- Feature engineering (text, categorical, and temporal features)
- Model training and hyperparameter tuning
- Evaluation and error analysis
- Generating predictions for a test set

## Data Description
- **development.csv**: Main training data. Contains columns such as `Id`, `title`, `article`, `source`, `timestamp`, `page_rank`, and `label` (target category).
- **evaluation.csv**: Test data with the same structure as training data, but without the `label` column.
- **sample_submission.csv**: Example format for submission.

### Data Cleaning Steps
- Removal of extra spaces, special characters, and invalid entries in text columns.
- Replacement of empty `source` fields with 'Unknown'.
- Handling of invalid timestamps (e.g., '0000-00-00 00:00:00') using `errors='coerce'` in pandas, converting them to `NaT`.
- Consistent text normalization for all relevant columns.

## Exploratory Data Analysis (EDA)
- **Category Distribution**: Visualized with count plots to understand class imbalance.
- **Source Analysis**: Top sources identified and plotted; coverage of top-N sources analyzed.
- **Temporal Patterns**: Heatmaps and bar plots show article publication trends by hour, day, and year.
- **Article Length**: Boxplots of word counts per category.
- **Other Trends**: Analysis of weekday/weekend, day segments (morning, afternoon, etc.), and yearly trends.

## Feature Engineering
- **Source Encoding**: Top-N sources (e.g., 200 or 250) are one-hot encoded; all others grouped as 'Other'.
- **PageRank Scaling**: The `page_rank` feature is scaled to [0, 1] using MinMaxScaler.
- **Text Features**: Title and article text are combined and vectorized using TF-IDF (1-3 grams, up to 25,000/30,000 features, English stopwords removed).
- **Temporal Features**: Extracted from `timestamp` (hour, day of week, month, year, day segment, is_weekend, etc.).
- **Feature Stacking**: All features are combined into a single sparse matrix for efficient modeling.

## Modeling Approach
- **Data Splitting**: Chronological split (70% train, 30% validation) to avoid data leakage.
- **Models Used**:
  - LinearSVC (with various regularization strengths)
  - Logistic Regression (with balanced class weights)
- **Hyperparameters**: C values and solver types are tuned for best macro F1-score.
- **Class Balancing**: Class weights are computed and used in model training.

## Evaluation & Results
- **Metrics**: Macro F1-score is the main metric due to class imbalance.
- **Validation**: Best model is selected based on validation F1-score.
- **Confusion Matrix**: Visualized to analyze misclassifications.
- **Per-Class F1**: Reported for each category to identify strengths and weaknesses.
- **Overfitting/Underfitting Checks**: Training and validation scores compared; gap analyzed.
- **Data Leakage Check**: Ensured by feature selection and split strategy.

## Final Model & Submission
- The best model is retrained on the full dataset (train + validation).
- Test data is processed with the same feature pipeline.
- Predictions are generated and saved as `submission5.csv`.
- Submission file contains `Id` and `Predicted` columns.

## Analysis & Insights
- **Feature Importances**: Top features for each class are extracted from the final model.
- **Class Weights**: Computed and reported for transparency.
- **Baseline Accuracy**: Majority class accuracy is reported for context.
- **Error Analysis**: Deep dive into confusion matrix and per-class performance.

## Reproducibility & Robustness
- All random seeds are fixed for reproducibility.
- The pipeline is robust to missing or invalid data (e.g., missing timestamps, empty text fields).
- Modular code structure allows for easy extension and experimentation.

## How to Run
1. Place `development.csv` and `evaluation.csv` in the project directory.
2. Open `notebook_309142_358794.ipynb` in Jupyter or VS Code.
3. Run all cells in order.
4. The final predictions will be saved as `submission5.csv`.

## Requirements
- Python 3.x
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- scipy

## Author
Prepared by: [Canberk Kandemir - Egehan Uysal]
Date: January 2026
