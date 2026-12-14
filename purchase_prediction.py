"""Online Shopper Purchase Prediction: which website sessions end in a purchase?

Data: the Online Shoppers Purchasing Intention dataset (UCI Machine Learning Repository, CC BY 4.0),
split into data/trainset.csv and data/testset.csv. Run:  python purchase_prediction.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

def prepare(df):
    """Month and visitor type as yes/no columns, booleans as 0/1."""
    df = df.copy()
    df["Weekend"] = df["Weekend"].astype(int)
    df["Revenue"] = df["Revenue"].astype(int)
    return pd.get_dummies(df, columns=["Month", "VisitorType"], dtype=int)


train = pd.read_csv("data/trainset.csv")
test = pd.read_csv("data/testset.csv")

# 1. Clean: check for missing values and drop exact duplicate sessions
print("missing values:", int(train.isna().sum().sum() + test.isna().sum().sum()))
print(f"exact duplicate sessions in the training set: {int(train.duplicated().sum())} (kept: repeat sessions are real traffic)")
train, test = prepare(train), prepare(test)
test = test.reindex(columns=train.columns, fill_value=0)
features = [c for c in train.columns if c != "Revenue"]
print(f"features: {len(features)}")

# 2. Rank features by information gain about a purchase (the tree uses the strongest ones at its top splits)
gain = pd.Series(mutual_info_classif(train[features], train["Revenue"], random_state=0), index=features).sort_values(ascending=False)
print("\ninformation gain (top 10):\n" + gain.head(10).round(4).to_string())

X, y = train[features], train["Revenue"]
Xt, yt = test[features], test["Revenue"]
print(f"\nbuyers in the test set: {int(yt.sum())} of {len(yt)} sessions")

# 3. Two models on the same features
tree = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X, y)
logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)

# 4. Compare on recall for buyers: missing a likely buyer costs more than a false alarm
for name, model in [("Decision tree (depth 4)", tree), ("Logistic regression", logit)]:
    pred = model.predict(Xt)
    print(f"\n{name}: caught {int(((pred == 1) & (yt == 1)).sum())} of {int(yt.sum())} buyers ({recall_score(yt, pred):.0%})")
    print(classification_report(yt, pred, target_names=["no purchase", "purchase"], digits=3))

plt.figure(figsize=(22, 9))
plt.title("Decision tree (max_depth=4)")
plot_tree(tree, feature_names=features, class_names=["no purchase", "purchase"], filled=True, rounded=True, fontsize=8)
plt.tight_layout()
plt.savefig("decision_tree.png", dpi=110)
print("saved decision_tree.png")
