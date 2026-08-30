# Diabetes Prediction using Machine Learning

A machine learning project that predicts whether a patient is likely to have diabetes based on diagnostic health measurements. Three classification models — Logistic Regression, K-Nearest Neighbors, and Random Forest — are trained and compared on the PIMA Indians Diabetes Dataset.

## Overview

This project walks through a complete supervised learning pipeline: loading and splitting the data, scaling features, training multiple classifiers, evaluating their performance, and using the best-performing model to predict the outcome for a new, unseen patient.

## Dataset

The project uses the **PIMA Indians Diabetes Dataset**, which contains diagnostic measurements for female patients of Pima Indian heritage, along with a binary outcome indicating the presence of diabetes.

**Features:**
- `Pregnancies` — Number of times pregnant
- `Glucose` — Plasma glucose concentration
- `BloodPressure` — Diastolic blood pressure (mm Hg)
- `SkinThickness` — Triceps skinfold thickness (mm)
- `Insulin` — 2-Hour serum insulin (mu U/ml)
- `BMI` — Body mass index
- `DiabetesPedigreeFunction` — Diabetes likelihood based on family history
- `Age` — Age in years

**Target:**
- `Outcome` — 1 if diabetic, 0 otherwise

## Project Workflow

1. **Import Libraries** — pandas, numpy, matplotlib, seaborn, and scikit-learn modules
2. **Load Dataset** — Read the PIMA diabetes CSV and split into features (`X`) and target (`y`)
3. **Train-Test Split** — 80/20 split, stratified on the target to preserve class balance
4. **Feature Scaling** — Standardize features using `StandardScaler` (used for Logistic Regression and KNN)
5. **Initialize Models** — Logistic Regression, K-Nearest Neighbors (k=5), and Random Forest (100 trees)
6. **Train Models** — Fit each model on the appropriate (scaled or raw) training data
7. **Evaluate Models** — Compare accuracy, confusion matrix, and classification report for each model
8. **New Patient Prediction** — Run all three models on a sample unseen patient record
9. **Visual Comparison** — Bar chart comparing accuracy across the three models

## Models Used

| Model | Feature Scaling Required |
|---|---|
| Logistic Regression | Yes |
| K-Nearest Neighbors (k=5) | Yes |
| Random Forest (100 estimators) | No |

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

Install dependencies with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Usage

1. Clone this repository
2. Download the PIMA Diabetes Dataset (`diabetes.csv`) and update the file path in the notebook to point to your local copy
3. Open `ML_AI_project.ipynb` in Jupyter Notebook or Google Colab
4. Run the cells in order to train the models and view results

## Results

Each model's accuracy, confusion matrix, and classification report are printed during evaluation. A bar chart at the end of the notebook visually compares the accuracy of all three models, making it easy to identify the best performer on this dataset.

## Project Structure

```
├── ML_AI_project.ipynb    # Main notebook with the full ML pipeline
└── README.md               # Project documentation
```

## Future Improvements

- Perform hyperparameter tuning (e.g., GridSearchCV) for each model
- Add cross-validation for more robust performance estimates
- Handle missing/zero values in features like Glucose, BloodPressure, and BMI
- Experiment with additional models such as SVM or Gradient Boosting
- Deploy the best model as an API using FastAPI

## License

This project is open source and available for educational use.
# diabetes_prediction
