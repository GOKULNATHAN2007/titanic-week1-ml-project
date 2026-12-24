# Titanic Survival Prediction — Week 1 Machine Learning Project

## 1. Project overview
This beginner-friendly project explores the Titanic passenger dataset and builds a supervised classification model to predict the `Survived` target (0 = did not survive, 1 = survived).

## 2. Dataset included
The dataset is already included in **`data/train.csv`**. You do not need to download a separate CSV file.

- 891 passenger records and 12 columns
- Target column: `Survived`
- Columns: `PassengerId`, `Survived`, `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`
- The Kaggle page supplied for this project is: https://www.kaggle.com/datasets/yasserh/titanic-dataset

The Kaggle dataset file is commonly named `Titanic-Dataset.csv`; in this project it is stored under the requested filename **`train.csv`**. The column names and values are retained. The project uses a local copy of the standard 891-row Titanic passenger table matching this schema.

## 3. Machine-learning concepts demonstrated
1. Load a CSV file using Pandas.
2. Inspect data using `head()`, `info()`, and `describe()`.
3. Identify missing values and duplicate rows.
4. Handle missing values using median and most-frequent imputation.
5. Demonstrate Label Encoding for `Sex` and One-Hot Encoding for `Embarked` in the cleaned output.
6. Perform exploratory data analysis (EDA) and create charts.
7. Separate features (`X`) and target (`y`).
8. Split data into training and testing sets.
9. Train a Random Forest classifier using a preprocessing pipeline.
10. Evaluate the model using accuracy, precision, recall, F1-score, classification report, and confusion matrix.
11. Save the trained model and output files.

## 4. Project folder structure
```text
titanic_week1_project/
├── data/
│   └── train.csv
├── models/                 # trained model is saved here after running
├── outputs/                # cleaned data, metrics and charts are saved here
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 5. Run on a Windows laptop using CMD
**Step 1 — Extract the ZIP**
Extract `Titanic_Week1_ML_Project_Full.zip` to a folder, for example Desktop.

**Step 2 — Open CMD in the project folder**
Open the extracted `titanic_week1_project` folder. Click the address bar, type `cmd`, and press Enter.

**Step 3 — Create a virtual environment**
```bat
python -m venv venv
```

**Step 4 — Activate it**
```bat
venv\Scripts\activate
```

**Step 5 — Install required libraries**
```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Step 6 — Run the program**
```bat
python main.py
```

The dataset is already in `data/train.csv`; no manual dataset download or renaming is required.

## 6. Files generated after running
- `outputs/titanic_cleaned.csv` — cleaned data plus encoding demonstration columns
- `outputs/age_distribution.png` — passenger age distribution
- `outputs/survival_by_sex.png` — survival counts by sex
- `outputs/survival_by_class.png` — survival counts by passenger class
- `outputs/correlation_heatmap.png` — numeric feature correlation heatmap
- `outputs/confusion_matrix.png` — model confusion matrix
- `outputs/model_metrics.csv` — accuracy, precision, recall and F1-score
- `models/titanic_survival_model.joblib` — saved trained pipeline

## 7. Important notes
- Run `python main.py` from the project folder. The program also resolves paths relative to `main.py`, so it can be launched from another working directory.
- Preprocessing for model evaluation is fitted inside a Scikit-learn pipeline after the train/test split, avoiding leakage from the test set.
- The LabelEncoder and One-Hot Encoding columns in the cleaned CSV are teaching demonstrations. The ML pipeline independently performs its own categorical encoding.
- Model scores can vary with software versions. Report the score printed by your own run rather than claiming a fixed accuracy in advance.
- This is a learning project using historical data, not a real-world survival prediction tool.
