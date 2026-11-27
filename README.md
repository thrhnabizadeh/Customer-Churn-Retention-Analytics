# Customer Churn Prediction & Retention Analytics

**Predicting customer churn with R, comparing interpretable and tree-based classifiers, and translating model trade-offs into retention decisions.**

## Project overview

This portfolio project analyzes **7,043 records** from the public IBM Telco Customer Churn demonstration dataset. The goals are to explore customer characteristics associated with churn, estimate churn risk using **logistic regression** and **random forest**, and examine how classification thresholds change the balance between identifying churners and contacting customers who would stay.

**Tools:** R, RStudio, `readr`, `dplyr`, `ggplot2`, `pROC`, `ranger`.

## Key descriptive findings

- **Overall churn:** 1,869 of 7,043 customers (**26.5%**).
- **Contract type:** month-to-month customers had a **42.7%** churn rate, compared with **11.3%** for one-year contracts and **2.8%** for two-year contracts.
- **Internet service:** fiber-optic customers had **41.9%** churn, compared with **19.0%** for DSL and **7.4%** for customers without internet service.
- **Monthly charges:** customers who churned paid an average of **$74.40** per month, versus **$61.30** for customers who stayed.

These are **descriptive associations**, not causal estimates.

## Methodology

1. Load and inspect the IBM Telco CSV; check duplicate customer IDs and missing values.
2. Set the 11 missing `TotalCharges` values to zero for customers with `tenure == 0`, documenting this assumption.
3. Exclude `customerID` from predictors.
4. Create a reproducible **80% training / 20% test** split (`set.seed(123)`).
5. Within the training partition, use an **80% internal training / 20% validation** split to select a classification threshold for each model by maximizing validation **F1** over thresholds 0.20–0.60.
6. Refit both models on the full training partition and report their performance on the test partition.
7. Calculate random-forest permutation feature importance.

**Evaluation caveat:** The test partition was also inspected during earlier exploratory runs. The internal validation approach avoids selecting the final threshold directly from the test outcomes in the published script, but these results should still be treated as exploratory rather than as an entirely untouched final benchmark. A fresh external test dataset would provide stronger confirmation.

## Model results

The test set contains **1,409 customers**, including **351 churners**.

| Model | Threshold | ROC-AUC | Accuracy | Precision | Recall | Churners identified |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression — default | 0.50 | 0.862 | 82.1% | 66.8% | 56.1% | 197 / 351 |
| Random forest — default | 0.50 | 0.863 | 82.6% | 70.1% | 52.7% | 185 / 351 |
| **Logistic regression — validation F1** | **0.30** | **0.862** | **77.2%** | **52.9%** | **79.2%** | **278 / 351** |
| **Random forest — validation F1** | **0.40** | **0.863** | **80.1%** | **59.2%** | **64.4%** | **226 / 351** |

ROC-AUC is threshold-independent, so the AUC does not change between threshold rows for the same model. The two models have nearly identical AUCs; the difference is too small to claim one is conclusively superior without additional uncertainty analysis.

## Feature importance

![Top 10 random-forest predictors of customer churn](Churn_Feature_Importance.png)

**Tenure, total charges, contract type, and monthly charges** were among the highest-ranked variables by random-forest permutation importance. Importance measures predictive contribution in this fitted model, **not causal influence**. Correlated predictors (for example, tenure and total charges) complicate attribution.

## Business implications

- **Retention outreach:** A lower threshold identifies more customers likely to churn but increases false-positive contacts. At its validation-selected threshold, logistic regression identifies **278 of 351** churners while also flagging **248** non-churners.
- **Resource allocation:** If outreach is costly or team capacity is limited, the random forest's validation-selected threshold gives higher precision (**59.2%**) but lower recall (**64.4%**).
- **Segment hypotheses:** Month-to-month contracts, fiber-optic service, and higher monthly charges are useful segments for further investigation. Any proposed retention offer should be tested experimentally before claiming it reduces churn.

**Model selection should ultimately be based on retention intervention cost, customer lifetime value, outreach capacity, and expected incremental benefit—not F1 alone.**

## Reproduce the analysis

1. Download the IBM Telco Customer Churn sample CSV (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) from its public dataset distribution.
2. Install R and the free packages: `install.packages(c("readr", "dplyr", "ggplot2", "pROC", "ranger"))`.
3. Open `Customer_Churn_Analysis.R` in RStudio.
4. **Update `input_path` and `output_dir` near the top of the script** to match your computer.
5. Run the script with **Source**. It exports descriptive summaries, threshold-validation tables, model comparison, and feature-importance chart.

## Repository files

- [`Customer_Churn_Analysis.R`](Customer_Churn_Analysis.R) — reproducible analysis code
- [`Churn_Model_Comparison_Validated.csv`](Churn_Model_Comparison_Validated.csv) — final reported model metrics
- [`Churn_Feature_Importance.png`](Churn_Feature_Importance.png) — model-interpretation chart

## Limitations

This is an **illustrative public dataset**, not a live retention deployment. Results may not generalize to other businesses or periods. The models were evaluated with a single random split, and neither probability calibration nor intervention ROI was established. Observed associations do not demonstrate that changing a contract, service, or price would prevent churn.
