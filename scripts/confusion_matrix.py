import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

from xgboost import XGBClassifier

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

genes = deg.index.tolist()

expr = expr.loc[
    expr.index.intersection(genes)
]

X = expr.T

y = labels["Group"].map(
    {"Normal":0,"TNBC":1}
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    random_state=42
)

model.fit(X_train,y_train)

pred = model.predict(X_test)

cm = confusion_matrix(
    y_test,
    pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot()

plt.title(
    "Confusion Matrix"
)

plt.savefig(
    "../figures/confusion_matrix.png",
    dpi=300
)

print("Confusion Matrix Saved")
