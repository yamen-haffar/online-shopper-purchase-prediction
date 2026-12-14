# Online Shopper Purchase Prediction

Predicting which website sessions end in a purchase, using the **Online Shoppers Purchasing Intention** dataset (12,330 sessions). Data analysis course project, November 2026.

## Results (test set: 2,466 sessions, 494 of them buyers)

| Model | Buyers caught (recall) | Accuracy |
|---|---|---|
| **Decision tree (depth 4)** | **239 of 494 (48%)** | 85% |
| Logistic regression | 173 of 494 (35%) | 84% |

Both models are about as accurate overall, but the shallow tree **catches far more of the buyers**, which is the point: missing a likely buyer costs more than a false alarm. And it stays readable, so a marketing team can see exactly which session behaviours signal a purchase.

![Decision tree](decision_tree.png)

**What the tree learned:** `PageValues` (how valuable the pages a visitor viewed are) is by far the strongest signal and splits first; then **November** traffic (holiday shopping), bounce rate, and how many product pages and admin pages the visitor opened.

## Method

1. **Check the data (pandas):** no missing values; 96 exact duplicate sessions in the training set, kept because repeat sessions are real traffic.
2. **Encode:** month and visitor type become yes/no columns; weekend and purchase become 0/1.
3. **Rank features** by information gain (mutual information) with the purchase.
4. **Train** a depth-4 decision tree and a logistic regression (scaled) on the same training set.
5. **Compare** on recall for the buyer class, plus precision and accuracy.

## Run it

```bash
pip install -r requirements.txt
python purchase_prediction.py     # prints the full report and saves decision_tree.png
```

## Data

`data/trainset.csv` and `data/testset.csv` are a train/test split of the [Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) (Sakar & Kastro, UCI Machine Learning Repository), licensed CC BY 4.0.

## Tech

Python · pandas · scikit-learn · matplotlib
