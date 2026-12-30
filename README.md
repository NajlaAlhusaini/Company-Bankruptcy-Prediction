# Company Bankruptcy Prediction

Predicting which companies will go bankrupt from their financial indicators, using XGBoost and Random Forest on a highly imbalanced dataset.

[**Notebook**](Company_Bankruptcy_Prediction.ipynb) · [**Presentation**](Presentation.pdf) · [**Dataset**](https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction)

## Summary

- **Problem:** only 3.23% of the companies went bankrupt, so a model that always predicts "healthy" is 96.8% accurate and finds no bankruptcy at all.
- **Approach:** two tuned tree ensembles, compared with two baselines and judged on the F1-score of the bankrupt class.
- **Result:** the final XGBoost model found 28 of the 44 bankrupt companies in the test set and wrongly flagged 2.9% of the healthy ones.

## My Role

This was a team project of five students for the Machine Learning course (IT461) at King Saud University. My part was:

- Evaluating the XGBoost model on the test set: metrics, confusion matrix, ROC and precision–recall curves, threshold selection and feature importance
- Building and evaluating the combined model (XGBoost + Random Forest, soft voting)
- Writing the results and discussion for both, along with the project motivation and part of the related work

**Team:** Najla Alhusaini, Tala Alqahtani, Juri Alanazi, Maryam Almazyad, Shatha Bin Mana

## Dataset

The Taiwanese Bankruptcy Prediction dataset (UCI, CC BY 4.0) covers 1999–2009: 6,819 company records, 95 financial indicators and 220 bankruptcies.

## Method

1. **Split:** stratified 80/20 train/test split, made before any step that learns from the data
2. **Feature filter:** one constant feature and 21 highly correlated ones (\|r\| > 0.90) removed, leaving 73
3. **Tuning:** randomized search with stratified 5-fold cross-validation, 60 combinations per ensemble
4. **Class imbalance:** class weighting compared with SMOTE, SMOTE-ENN and SMOTE-Tomek
5. **Decision threshold:** chosen on the training set only; a separate analysis tests thresholds for different error costs

## Results

Test set of 1,364 companies, 44 of them bankrupt. Precision, recall and F1 are for the bankrupt class.

| Model | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Majority-class baseline | 0.000 | 0.000 | 0.000 | 0.500 | 0.032 |
| Logistic Regression | 0.376 | 0.246 | 0.795 | 0.905 | 0.318 |
| **XGBoost (final model)** | **0.509** | **0.424** | 0.636 | 0.949 | 0.474 |
| Random Forest | 0.462 | 0.349 | 0.682 | 0.951 | 0.487 |
| Combined (soft voting) | 0.483 | 0.389 | 0.636 | **0.954** | **0.526** |

![ROC and precision–recall curves of the three tuned models](model_curves.png)

![XGBoost confusion matrix and its 15 most important indicators](xgboost_results.png)

## What We Learned

- **Tuning with class weighting helped most.** It raised the cross-validation F1 of XGBoost from 0.262 to 0.462. The SMOTE methods reached 0.380 at best.
- **Combining the models did not improve the decisions.** It ranked companies better, but its cross-validation F1 was almost the same as XGBoost alone (0.464 vs 0.462). Both models missed the same 13 bankruptcies.
- **Debt and weak earnings are the main warning signs.** The two ensembles share 11 of their top 15 indicators.
- **The best threshold depends on the cost of a miss.** If a missed bankruptcy costs 20 times a false alarm, a lower threshold cuts the total cost of XGBoost by 14%.

## Limitations

The test set has only 44 bankruptcies, so the scores are uncertain. The data comes from one country and an older period, so the model would need retraining before use elsewhere. It suits early screening, not final decisions.

## How to Run

1. Download `data.csv` from the dataset page and rename it `Company Bankruptcy row data.csv`.
2. Put it in a folder named `IT461` in your Google Drive.
3. Open the notebook in Google Colab and choose **Runtime → Run all**. No GPU is needed.

The notebook was run with Python 3.13, scikit-learn 1.6.1, XGBoost 3.4.1 and imbalanced-learn 0.14.2.
