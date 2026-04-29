```markdown
# Titanic Survival Analysis – TechX Internship Assignment
This project explores the Titanic dataset by applying data cleaning, visualization, and basic machine learning techniques to predict passenger survival.

# Objective
The objective of this project is to understand the key factors that influenced survival on the Titanic and to compare the performance of two models:

1. Logistic Regression (baseline model)
2. Random Forest Classifier

# Project Files
```titanic_survival_analysis.ipynb
titanic_analysis.py
requirements.txt
README.md
````

# Dataset
The dataset is loaded directly using seaborn:

```python
sns.load_dataset("titanic")
````

# What I Did
1. Loaded and explored the dataset.
2. Removed columns with too many missing values or repeated information.
3. Filled missing values in `age` using the median.
4. Filled missing values in `embarked` using the most frequent value.
5. Converted categorical variables into numerical format using encoding.
6. Created visualizations to understand survival patterns:
  a. Survival by passenger class and gender.
  b. Age distribution by survival.
7. Trained two models: Logistic Regression and Random Forest.
8. Evaluated both models using Accuracy and F1 Score.
9. Included confusion matrices to better understand model performance.

# How to Run
1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the notebook:

```bash
jupyter notebook titanic_survival_analysis.ipynb
```

Or run the Python script:

```bash
python titanic_analysis.py
```

# Summary
Logistic Regression served as a strong foundation, but the Random Forest model performed slightly better overall.
