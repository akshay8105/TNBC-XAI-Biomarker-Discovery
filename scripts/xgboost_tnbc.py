import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

from xgboost import XGBClassifier

# ------------------------
# Load Data
# ------------------------

expr = pd.read_csv(
    "../results/Expression_Matrix.csv",
    index_col=0
)

labels = pd.read_csv(
    "../results/Sample_Labels.csv"
)

deg = pd.read_csv(
    "../results/TNBC_Significant_DEGs.csv",
    index_col=0
)

# ------------------------
# Select Significant Genes
# ------------------------

genes = deg.index.tolist()

expr = expr.loc[
    expr.index.intersection(genes)
]

# genes x samples -> samples x genes

X = expr.T

y = labels["Group"].map(
    {"Normal":0, "TNBC":1}
)

print(X.shape)
print(y.shape)

# ------------------------
# Train Test Split
# ------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ------------------------
# XGBoost
# ------------------------

model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

prob = model.predict_proba(X_test)[:,1]

print(
    "Accuracy:",
    accuracy_score(y_test, pred)
)

print(
    "ROC-AUC:",
    roc_auc_score(y_test, prob)
)
