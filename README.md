# Mushroom Classification

A machine learning classification project using the Mushroom Dataset.

## Project Goal

The goal is to classify mushrooms as:

- 0 → Edible
- 1 → Poisonous

I trained and compared four machine learning models:

- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Logistic Regression

## Dataset

Mushroom Classification Dataset from Kaggle:

https://www.kaggle.com/datasets/uciml/mushroom-classification

The dataset contains 8,124 mushroom observations and categorical features describing mushroom characteristics.

## Project Workflow

1. Load the dataset
2. Explore the data
3. Check class balance
4. Analyze categorical features
5. Remove the uninformative `stalk-root` feature
6. Encode categorical variables using OneHotEncoder
7. Split data into training and testing sets
8. Build ML pipelines
9. Train four classification models
10. Evaluate the models
11. Perform 5-fold cross-validation
12. Compare model performance

## Models

### KNN

Test F1:

1.000

5-fold CV mean F1:

0.9265

### Decision Tree

Test F1:

1.000

5-fold CV mean F1:

0.9546

### Random Forest

Test F1:

1.000

5-fold CV mean F1:

0.9347

### Logistic Regression

Test F1:

0.9987

5-fold CV mean F1:

0.9381

## Results

| Model | Test F1 | CV Mean F1 |
|---|---:|---:|
| KNN | 1.0000 | 0.9265 |
| Decision Tree | 1.0000 | 0.9546 |
| Random Forest | 1.0000 | 0.9347 |
| Logistic Regression | 0.9987 | 0.9381 |

## Best Model

Based on 5-fold cross-validation F1-score, the Decision Tree performed best with a mean F1-score of 0.9546.

However, the cross-validation scores varied between folds, so further hyperparameter tuning and repeated cross-validation could be used to improve model stability.

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
