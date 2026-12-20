# beyond-grades-xai
# Student Dropout Risk Prediction | Machine Learning & Explainable AI

An end-to-end machine learning project that predicts student dropout risk using academic performance, attendance, financial background, and behavioural indicators, with an interactive Streamlit application and SHAP-based Explainable AI.

## 1. Project Overview

Student dropout is an important challenge for educational institutions. Identifying students who may need additional support can help educators make more informed decisions about academic guidance and student welfare.

This project develops a binary classification model to estimate student dropout risk using student-related data. It combines exploratory data analysis, feature selection, preprocessing, model comparison, and Explainable AI (XAI) to investigate patterns associated with dropout risk.

The trained XGBoost model is integrated into an interactive Streamlit application that accepts student information and displays a predicted risk category and estimated probability.

**Project type:** Supervised Machine Learning — Binary Classification

**Objective:** Predict student dropout risk and interpret the factors influencing model predictions.

## 2. Demo

### Application Preview



The Streamlit application allows users to enter student background, academic performance, attendance, and behavioural information before submitting the form for a dropout-risk assessment.

- **Application:** Streamlit web application
- **Deployment status:** Local application
- **Live demo:** Not deployed yet

To display the screenshot, save the application image as `images/student-dropout-risk.png` and commit it to your GitHub repository.

## 3. Problem Statement and Impact

### Problem Statement

Educational institutions need ways to identify students who may be at risk of dropping out. Academic performance, attendance, financial circumstances, and behavioural indicators can provide useful information for understanding student outcomes.

This project applies machine learning to estimate dropout risk from selected student attributes and uses SHAP to make the model's behaviour more interpretable.

### Intended Users

- Academic advisors and student-support teams
- Educators and faculty members
- Educational institutions
- Researchers working with educational data analytics

### Expected Impact

- Support the early identification of students who may need additional assistance.
- Help educators explore patterns associated with student dropout.
- Provide interpretable model insights through SHAP.
- Support data-informed student monitoring and intervention planning.

The system is designed as a decision-support prototype. Its predictions should complement, not replace, human judgement and direct engagement with students.

## 4. Dataset

### Dataset Information

The project uses the original CSV file: [Download Dataset](https://github.com/aleenamundackal/beyond-grades-xai/blob/main/Early%20Student%20Attrition%20%26%20Academic%20Risk%20Forecasting%20System.csv)

`Early Student Attrition & Academic Risk Forecasting System.csv`

| Property                       | Details               |
| ------------------------------ | --------------------- |
| Total records                  | 100,000               |
| Original columns               | 34                    |
| Selected input features        | 19                    |
| Target variable                | `dropout`             |
| Problem type                   | Binary classification |
| Missing values in original CSV | 0                     |
| Duplicate rows in original CSV | 0                     |
| Training records               | 80,000                |
| Testing records                | 20,000                |
| Train/test split               | 80:20                 |

**Dataset source:** Original publisher or download URL not yet verified. The CSV was supplied for this project.

### Target Distribution

The target variable is `dropout`.

| Target value                |     Records |  Percentage |
| --------------------------- | ----------: | ----------: |
| 0 — Not labelled as dropout |      67,996 |      68.00% |
| 1 — Labelled as dropout     |      32,004 |      32.00% |
| **Total**                   | **100,000** | **100.00%** |

The target classes are moderately imbalanced. SMOTE is used during training to balance the class distribution.

### Features Used

The original dataset contains student-related academic, financial, and behavioural information. Feature selection reduces the input space to 19 features.

**Student background**

- First-generation student status
- Disability status
- Family income level
- Scholarship holder
- Tuition payment status

**Academic performance**

- Admission grade
- Units passed
- Units failed
- First-semester GPA

**Attendance and engagement**

- Attendance rate
- Assignment submission rate
- LMS logins per week
- Library visits per month
- Missed deadlines

**Behavioural and lifestyle indicators**

- Weekly work hours
- Extracurricular activities
- Stress level
- Satisfaction score
- Sleep hours

The `dropout` column is the target and is not used as an input feature.

### Feature Selection

Numerical correlation analysis and categorical association analysis using chi-square tests and Cramér's V were used to guide feature selection.

The notebook removes 14 columns from the original dataset, including an identifier, selected demographic or categorical fields, second-semester GPA, and other features considered redundant or less suitable for the intended prediction task.

The resulting modelling dataset contains 19 input features and one target column.

## 5. Machine Learning Approach

The project follows an end-to-end classification workflow.

### Step 1: Exploratory Data Analysis

- Inspected dataset dimensions, column types, and target distribution.
- Checked for missing values and duplicate records.
- Investigated numerical relationships and categorical associations.
- Examined numerical features for potential outliers.

### Step 2: Feature Selection

- Used correlation analysis for numerical features.
- Used chi-square tests and Cramér's V for categorical associations.
- Removed selected identifiers and less useful or redundant features.
- Excluded second-semester GPA to reduce redundancy and the risk of using information unavailable at an early prediction stage.

### Step 3: Train/Test Split

The dataset was divided into training and test sets using an 80:20 split, with stratification and a random seed of 42.

- Training set: 80,000 records
- Test set: 20,000 records

### Step 4: Preprocessing

- Encoded `family_income_level` using LabelEncoder.
- Standardized numerical features using StandardScaler.
- Applied SMOTE to balance the training classes.

After SMOTE, each training class contained 54,397 records.

### Step 5: Model Training and Comparison

The following classifiers were evaluated:

- Logistic Regression
- Gaussian Naive Bayes
- Decision Tree
- Random Forest
- XGBoost
- Voting Classifier

GridSearchCV with five-fold cross-validation was used to tune Logistic Regression and Gaussian Naive Bayes.

### Step 6: Model Evaluation

The classifiers were evaluated on the held-out test set. The notebook records accuracy for each model, with the Voting Classifier achieving the highest recorded test accuracy.

### Step 7: Explainable AI

SHAP was used with XGBoost to examine global feature importance and the direction of feature contributions.

### Step 8: Application Integration

The trained XGBoost model and associated preprocessing artifacts were saved using Joblib and loaded into the Streamlit application for interactive predictions.

## 6. Model Performance

The following test accuracy values are recorded in the notebook.

| Model                 | Test Accuracy |
| --------------------- | ------------: |
| Logistic Regression   |        81.62% |
| Gaussian Naive Bayes  |        80.65% |
| Decision Tree         |        78.27% |
| Random Forest         |        81.46% |
| XGBoost               |        82.73% |
| **Voting Classifier** |    **82.89%** |

### Model Selection

The Voting Classifier achieved the highest recorded test accuracy of **82.89%**, while XGBoost achieved **82.725%**.

XGBoost was selected for the Streamlit application and SHAP analysis because its tree-based structure supports SHAP TreeExplainer and provides a straightforward way to integrate prediction and explanation around one trained model.

The Voting Classifier's slightly higher accuracy is acknowledged; the deployed model was selected with explainability and application integration in mind.

## 7. Key Insights and Findings

### Model Comparison

- The Voting Classifier achieved the highest recorded accuracy at 82.89%.
- XGBoost achieved 82.73%, close to the Voting Classifier's result.
- Logistic Regression and Random Forest produced similar results, at approximately 81.5–81.6%.
- The Decision Tree achieved the lowest recorded test accuracy, at 78.27%.

### SHAP-Based Interpretation

The notebook uses SHAP bar and beeswarm plots to interpret the XGBoost model.

The recorded analysis highlights the following influential features:

1. First-semester GPA
2. Attendance rate
3. Units failed
4. Tuition payment status
5. Missed deadlines
6. Family income level
7. Stress level

The SHAP visualizations suggest that first-semester GPA is an important predictor. The recorded interpretation indicates that lower GPA values tend to push predictions towards dropout, while higher GPA values tend to push them away from dropout.

The analysis also highlights failed units, tuition payment status, missed deadlines, family income level, and stress level as relevant features in the model's predictions.

These findings describe associations learned by the model. They do not establish causation or imply that the same patterns apply to every student.

## 8. Challenges Faced and How They Were Addressed

### 1. Feature Selection

The original dataset contains 34 columns, including identifiers, demographic attributes, and potentially redundant academic features.

**Approach:** Numerical correlation analysis and categorical association analysis were used to guide feature selection, resulting in 19 model input features.

### 2. Class Imbalance

The original dataset contains 67,996 records in class 0 and 32,004 records in class 1.

**Approach:** SMOTE was applied to the training data, producing balanced classes with 54,397 records each.

### 3. Decision Tree Overfitting

The notebook records 100% training accuracy for an unrestricted Decision Tree, indicating potential overfitting.

**Approach:** Limiting the tree depth to five reduced model complexity, although the resulting test accuracy remained lower than that of the leading models.

### 4. Model Selection

Different classifiers produced different test accuracy values, and the model with the highest accuracy was not the one selected for the application.

**Approach:** The Voting Classifier achieved the highest recorded accuracy, but XGBoost was chosen for deployment because it supports SHAP TreeExplainer and allows predictions and tree-based explanations to be developed around a single trained model.

### 5. Prediction Interpretability

A predicted risk category alone does not explain how input features influence the result.

**Approach:** SHAP bar and beeswarm plots were used to investigate global feature importance and feature contributions in XGBoost predictions.

## 9. How to Run Locally

### Prerequisites

- Python 3.10 or another version compatible with the project dependencies
- Git
- pip

### Step 1: Clone the Repository

```bash
git clone https://github.com/aleenamundackal/beyond-grades-xai.git
cd beyond-grades-xai
```

### Step 2: Create a Virtual Environment

**Windows Command Prompt**

```bat
python -m venv ML_Project
ML_Project\Scripts\activate.bat
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

Make sure the dependency file lists the packages and compatible versions required by the application.

### Step 4: Verify the Model Artifacts

The application expects these files in the project root:

```text
dropout_model.pkl
dropout_scaler.pkl
dropout_income_encoder.pkl
dropout_columns.pkl
```

Ensure the files are available and were generated using the same training and preprocessing workflow.&#x20;

### Step 5: Run the Application

```bash
streamlit run app.py
```

Open the local URL printed in the terminal, usually:

`http://localhost:8501`

### Step 6: Make a Prediction

1. Enter student background information.
2. Enter academic performance and behavioural indicators.
3. Submit the form.
4. Review the predicted risk category and estimated probability.

## 10. Limitations and Future Improvements

### Limitations

- The dataset's original publisher, collection methodology, and licensing details have not yet been verified.
- The model has not been demonstrated to generalize to different institutions or student populations.
- SHAP explains model behaviour, not causal relationships.
- The system should not be used as the sole basis for decisions affecting students.

### Future Improvements

- Add precision, recall, F1-score, ROC-AUC, and a confusion matrix.
- Improve input validation and error handling.
- Evaluate model fairness across relevant student groups.
- Document dataset provenance, licensing, and intended use.

## 11. Tech Stack and Contact

### Technology Stack

| Technology       | Purpose                                                                    |
| ---------------- | -------------------------------------------------------------------------- |
| Python           | Core programming language                                                  |
| Pandas           | Data manipulation and analysis                                             |
| NumPy            | Numerical operations                                                       |
| Scikit-learn     | Preprocessing, classification, model evaluation, and hyperparameter tuning |
| Imbalanced-learn | SMOTE-based class balancing                                                |
| XGBoost          | Gradient-boosting classification                                           |
| SHAP             | Explainable AI and feature interpretation                                  |
| Joblib           | Saving and loading model artifacts                                         |
| Streamlit        | Interactive web application                                                |
| Matplotlib       | Data visualization                                                         |
| Jupyter Notebook | Exploratory analysis and model development                                 |

### Author

**Aleena Paulose**

- **GitHub:** [GitHub](https://github.com/aleenamundackal/beyond-grades-xai)
- **LinkedIn:** [LinkedIn](https://www.linkedin.com/in/aleena-paulose-b6319031b/)
- **Email:** [aleenapaulose2002@gmail.com](mailto\:aleenapaulose2002@gmail.com)

---

### Disclaimer

This project is an academic machine learning prototype designed to explore student dropout-risk prediction and explainability. Its outputs should be treated as supplementary information rather than definitive assessments of individual students. Real-world use requires appropriate validation, privacy safeguards, fairness evaluation, and human oversight.

