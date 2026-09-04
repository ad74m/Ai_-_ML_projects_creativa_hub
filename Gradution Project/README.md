# Smart Recruitment Assistant - Candidate Job-Change Prediction

*(Referred to in the author's portfolio as "Employee Turnover Prediction")*

## Project Overview
An end-to-end machine learning system that predicts whether a job/training candidate is likely to look for a new job (target = 1) or stay (target = 0), based on demographic, educational, experience, and company-related information. The goal is to help recruitment and HR teams screen candidates and understand the factors driving attrition risk.

## Dataset
- File: `aug_train.csv`, included in this repository under `Project Files/`.
- Shape: 19,158 rows x 14 columns
- Columns: `enrollee_id`, `city`, `city_development_index`, `gender`, `relevent_experience`, `enrolled_university`, `education_level`, `major_discipline`, `experience`, `company_size`, `company_type`, `last_new_job`, `training_hours`, `target`
- Target distribution: 75.07% stay (14,381) vs. 24.93% job change (4,777) - an imbalanced target.
- No duplicate records found (0).
- Missing values present in: `gender` (4,508), `company_type` (6,140), `company_size` (5,938), `major_discipline` (2,813), `last_new_job` (423), `education_level` (460), `enrolled_university` (386), `experience` (65).

## Tools & Technologies
- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn (Logistic Regression, Random Forest, SVM, Decision Tree, preprocessing, metrics)
- XGBoost
- joblib
- FastAPI
- Streamlit
- Jupyter Notebook

## Project Workflow
1. Load and Understand the Dataset
2. Data Quality Check (missing values, duplicates)
3. Exploratory Data Analysis
4. Feature Engineering
5. Business-Oriented Exploratory Analysis
6. Prepare Data for Machine Learning (train/test split)
7. Data Transformation and Preprocessing
8. Model Training (5 classification models)
9. Model Evaluation
10. Model Comparison
11. Business Insights
12. Save and Test the Final Model
13. Deployment

## Data Cleaning & Preparation
- Missing values: numerical features imputed with the median, categorical features imputed with the most frequent value.
- Outliers: detected via boxplots and capped using the IQR method.
- Feature engineering: `experience` converted to numeric, an experience-level group feature, a training-hours category feature, and an ordinal `company_size` mapping.
- Encoding: categorical features one-hot encoded (drop_first=True).
- Standardization: numerical features scaled with StandardScaler.

## Analysis & Visualization
Five classification models were trained and evaluated on Accuracy, Precision, Recall, F1-Score, a classification report, and a confusion matrix:

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| SVM | 78.60% | 59.39% | 44.71% | 51.02% |
| Decision Tree | 78.47% | 59.15% | 43.98% | 50.45% |
| XGBoost | 78.24% | 57.97% | 46.07% | 51.34% |
| Logistic Regression | 77.71% | 58.18% | 37.59% | 45.67% |
| Random Forest | 77.71% | 55.22% | 40.42% | 46.67% |

Best model (by accuracy): SVM, saved as the final deployed model.

## Key Insights
- Overall job-change rate across all candidates: 24.93% (4,777 of 19,158).
- Top predictive features (Random Forest importance): `training_hours`, `city_development_index`, `experience`, `company_size`, city, relevant experience, university enrollment status, training-hours category, education level (Masters), and gap since last job.
- Job-change rate by company type is highest for "Other" (23.97%) and Early Stage Startups (23.55%), and lowest for Funded Startups (13.99%).
- Job-change rate by major discipline is highest for "Other" (26.77%), Business Degree (26.30%), and STEM (26.16%), and lowest for Arts (20.95%).

## Deployment
- Trained model and preprocessing objects saved with joblib: `hr_model.joblib`, `scaler.joblib`, `num_imputer.joblib`, `cat_imputer.joblib`, `feature_columns.joblib`, plus `final_recruitment_model.pkl` and `model_metadata.pkl`.
- `api.py` - FastAPI service exposing a `/predict` endpoint.
- `app.py` - Streamlit app ("HR Job Change Predictor") that collects candidate inputs and calls the FastAPI endpoint.

## Project Structure
```text
Gradution Project/
├── README.md
├── Presentation/
├── Project Files/
│   ├── Final_Project.ipynb
│   ├── api.py
│   ├── app.py
│   ├── aug_train.csv
│   ├── cat_imputer.joblib
│   ├── feature_columns.joblib
│   ├── final_recruitment_model.pkl
│   ├── hr_model.joblib
│   ├── model_metadata.pkl
│   ├── num_imputer.joblib
│   └── scaler.joblib
└── Project Ideas/
```

## How to Use
1. Open `Project Files/Final_Project.ipynb` in Jupyter Notebook and run the cells sequentially (the dataset `aug_train.csv` is in the same folder).
2. To run the API: from `Project Files/`, start the FastAPI service, e.g. `uvicorn api:app --reload`.
3. To run the app: from `Project Files/`, launch the Streamlit interface with `streamlit run app.py`, which sends requests to the FastAPI endpoint.

## Project Objective
Demonstrates an end-to-end ML workflow - from data cleaning and EDA, through feature engineering and multi-model comparison, to business-insight extraction and deployment via a FastAPI service and an interactive Streamlit app.

## Author
**Adham Ashraf**
