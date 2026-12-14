# Online Shopper Purchase Prediction

Predicting which website sessions end in a purchase, using the **Online Shoppers Purchasing Intention** dataset (UCI Machine Learning Repository, 12,330 sessions). Data analysis course project, November 2026.

## Results

| Model | Buyers caught (recall on the 494 buyers in the test set) |
|---|---|
| **Decision tree (depth 4)** | **58%** |
| Logistic regression | 36% |

The shallow tree catches far more buyers while staying readable: a marketing team can see exactly which session behaviours signal a purchase.

![Decision tree](decision_tree.png)

## Method

1. **Cleaning (pandas):** 12,330 sessions; checked missing values, removed 96 duplicates, encoded month and visitor type.
2. **Feature selection:** kept 10 of 19 features ranked by **information gain**.
3. **Models (scikit-learn):** a depth-4 decision tree and a logistic regression, trained on the same split.
4. **Evaluation:** compared on recall for the buyer class, since missing a likely buyer costs more than a false alarm.

## Tech

Python · pandas · scikit-learn · matplotlib

*Course work: the notebook is not published, to respect academic integrity rules. The write-up and results are mine.*
