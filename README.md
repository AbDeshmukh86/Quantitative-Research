# 📈 Quantitative Research | J.P. Morgan Chase & Co.

An end-to-end quantitative analysis project completed as part of the J.P. Morgan Chase & Co. Quantitative Research Job Simulation on Forage. This repository contains statistical models for commodity price forecasting and credit risk evaluation.

---

## 🗂️ Project Structure

* **Task 1: Natural Gas Price Forecasting** - Time series analysis and extrapolation of commodity prices.
* **Task 2: Credit Risk Modeling** - Machine learning classification and dynamic programming for probability of default and expected loss calculations.

---

## 🛠️ Methodologies & Task Breakdown

### Task 1: Natural Gas Price Forecasting

* Loaded and parsed historical natural gas price data from `Nat_Gas.csv` containing dates and prices.


* Plotted natural gas prices over time to analyze monthly averages and yearly trends.


* Performed seasonal decomposition using an additive model with a 12-month period to separate the data into observed prices, a trend component, a seasonal component, and residuals.


* Trained a predictive model achieving a training R² of 0.9352 and a testing R² of 0.8265.


* The model yielded a Root Mean Square Error (RMSE) of 0.1547 on the training set and 0.2007 on the testing set.



### Task 2: Credit Risk Modeling & FICO Bucketing

* Ingested `Loan_data.csv` to analyze borrower metrics including credit lines outstanding, loan amount, total debt, income, years employed, FICO score, and default status.


* Engineered new financial features including Debt-to-Income (DTI) ratio, Loan-to-Income ratio, and Debt per Credit Line.


* Evaluated multiple classification pipelines including Logistic Regression, SGD (ElasticNet), SVM, Random Forest, and LightGBM to predict loan defaults.


* Selected the SGDClassifier with ElasticNet penalty as the optimal model, achieving an ROC-AUC score of 0.999995 and a Log Loss of 0.002643.


* Implemented a Dynamic Programming (DP) algorithm to maximize log-likelihood and determine optimal internal FICO score boundaries.


* Established optimal FICO boundaries at 521, 581, 641, and 697 to assign categorical FICO ratings from A to E.


* Built a function to predict Probability of Default (PD) and Expected Loss based on borrower inputs and a 90% Loss Given Default (LGD) assumption.


* Saved the model package as `credit_risk_model.joblib` using plain numpy arrays to ensure version-independent inference.



---

## 📊 Key Findings & Results

* **Natural Gas Extrapolation:** The seasonal decomposition successfully captured the recurring 12-month cyclical nature of natural gas prices, allowing for robust trend forecasting.


* **Credit Default Predictors:** FICO score, years employed, and debt per credit line demonstrated negative correlation with default rates, while credit lines outstanding and DTI ratio showed strong positive correlation with defaults.


* **Optimal FICO Brackets:** The DP bucketing algorithm identified the lowest risk (Rating A) as FICO scores 697 and above, while the highest risk (Rating E) fell below 521.


* **Model Deployment:** Exporting the model weights and scaler metrics as native numpy structures prevents `scikit-learn` version mismatch errors during production deployment.
