# HR Attrition & Performance Prediction

End-to-end machine learning project predicting **employee attrition** (classification) and **next-year performance scores** (regression) using HR analytics data (`hr_attrition_performance.csv`). Completed as part of the Career Shaper 102-question data science assignment.

## Overview
- **Attrition Prediction (Classification):** Balanced Random Forest Classifier (`class_weight='balanced'`, `n_estimators=50`, `max_depth=12`) to predict whether an employee will leave or stay.
- **Performance Prediction (Regression):** Random Forest Regressor (`n_estimators=50`, `max_depth=10`) to predict `performance_score_next_year`.
- **Train/Test Split:** 80/20 split (`random_state=42`), with stratification on the attrition target.

## Key Results

### Attrition Prediction (Test Set: 1,114 Employees)
| Metric | Value |
| :--- | :---: |
| Accuracy | ~77.7% |
| Precision (Left) | ~25.9% |
| Recall (Left) | ~10.0% |
| F1-Score (Left) | ~14.5% |
| ROC-AUC | 0.5447 |

**Top Attrition Drivers:** `years_in_current_role`, `monthly_income_12000 INR`, `years_at_company`, `num_companies_worked`, `engagement_survey_score`.

### Performance Score Prediction (Regression)
| Metric | Value |
| :--- | :---: |
| R² Score | 0.3175 |

**Top Performance Drivers:** `job_satisfaction`, `training_hours_last_year`, `work_life_balance`, `environment_satisfaction`, `remote_work_ratio`.

## Repository Contents
- `hr_ML_Project_QUESTIONS.ipynb` — Complete solved notebook (Q1–Q102)
- `hr_attrition_performance_report.pdf` — Summary report with metrics, visual charts, and HR recommendations
- `hr_predictions_output.csv` — Exported test-set predictions *(optional)*
- `hr_attrition_performance.csv` — Dataset *(optional)*
- `*.pkl` — Saved Random Forest models and scalers via `joblib` *(optional)*

## Key Recommendations
1. **Address Role Stagnation:** Focus internal mobility, upskilling, and stay interviews on employees spending extended time in the same role.
2. **Invest in Satisfaction & Training:** Expand L&D programs and support work-life balance and work environment satisfaction to lift performance.
3. **Tune Thresholds & Retrain:** Adjust the classification threshold to improve recall on high-risk employees and retrain models quarterly with updated HR data.
