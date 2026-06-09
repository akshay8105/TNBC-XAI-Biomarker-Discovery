import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# Load expression matrix
expr = pd.read_csv(
    "../results/Expression_Matrix.csv",
    index_col=0
)

# Load labels
labels = pd.read_csv(
    "../results/Sample_Labels.csv"
)

# Load significant DEGs
deg = pd.read_csv(
    "../results/TNBC_Significant_DEGs.csv",
    index_col=0
)

# Select significant genes
genes = deg.index.tolist()

expr = expr.loc[
    expr.index.intersection(genes)
]

# Transpose: samples x genes
X = expr.T

# Labels
y = labels["Group"].map(
    {"Normal":0, "TNBC":1}
)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# XGBoost model
model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    random_state=42
)

model.fit(X_train, y_train)

# SHAP analysis
explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_test)

# Summary plot
shap.summary_plot(
    shap_values,
    X_test,
    show=False
)

plt.tight_layout()

plt.savefig(
    "../figures/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

# Feature importance
importance = pd.DataFrame({
    "Gene": X_test.columns,
    "Importance": abs(shap_values).mean(axis=0)
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

importance.to_csv(
    "../results/Top_SHAP_Biomarkers.csv",
    index=False
)

print("\nTop 20 SHAP Biomarkers\n")
print(importance.head(20))
