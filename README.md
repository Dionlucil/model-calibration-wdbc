# Model calibration on the Wisconsin Diagnostic Breast Cancer data

Do predicted probabilities match observed frequencies? This notebook compares logistic regression, random forest and gradient boosting on ROC AUC, Brier score, log loss and expected calibration error (ECE), and tests whether Platt scaling or isotonic regression fixes the random forest.

## Data
Wisconsin Diagnostic Breast Cancer (Wolberg, Street and Mangasarian), UCI Machine Learning Repository. 569 samples, 30 numeric features, 212 malignant and 357 benign. Loaded through `sklearn.datasets.load_breast_cancer`, so no download is needed.

## Method
Five repeats of stratified 5-fold cross-validation. All metrics are computed on out-of-fold predictions. Calibrators are fitted inside each training fold.

## Results (mean of 5 repeats)

| Model | AUC | Brier | Log loss | ECE |
|---|---|---|---|---|
| Logistic regression | 0.995 | 0.019 | 0.073 | 0.018 |
| Random forest | 0.990 | 0.031 | 0.120 | 0.030 |
| Gradient boosting | 0.991 | 0.034 | 0.127 | 0.029 |
| RF + Platt | 0.990 | 0.030 | 0.117 | 0.032 |
| RF + isotonic | 0.988 | 0.030 | 0.133 | 0.018 |

Isotonic calibration lowers the forest's ECE to the level of logistic regression, but its log loss rises because isotonic outputs hit 0 and 1, which log loss punishes heavily.

## Limits
One dataset from one imaging protocol. The repeats reuse the same 569 patients, so the spread across repeats understates real uncertainty. ECE with 10 bins is coarse at this sample size.

## Files
- `calibration_wdbc.ipynb`: executed notebook with code and outputs
- `figures/`: charts from the notebook
- `cards/`: summary graphics
- `results_summary.csv`: metric means and standard deviations

## Run it
```
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook calibration_wdbc.ipynb
```

## References
- Platt (1999). Probabilistic outputs for support vector machines.
- Niculescu-Mizil and Caruana (2005). Predicting good probabilities with supervised learning. ICML.
- Guo, Pleiss, Sun and Weinberger (2017). On calibration of modern neural networks. ICML.
