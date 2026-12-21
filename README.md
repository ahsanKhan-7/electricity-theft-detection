# Electricity Theft Detection

Machine learning project (Machine Learning Essentials) that ranks electricity consumers by theft risk from daily smart meter readings (SGCC dataset).

- `notebook/` : full Colab notebook (preprocessing, EDA, feature selection, Logistic Regression and XGBoost, evaluation)
- `index.html` : single page website (live demo, results, method)
- `api/predict.py` : Vercel Python function that scores customers with the trained XGBoost model
- `model/` : exported model and metadata

The score is a ranking aid, not proof of theft.
