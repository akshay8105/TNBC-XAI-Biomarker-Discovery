import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "../results/Top_SHAP_Biomarkers.csv"
)

top20 = df.head(20)

plt.figure(
    figsize=(8,8)
)

plt.barh(
    top20["Gene"],
    top20["Importance"]
)

plt.gca().invert_yaxis()

plt.xlabel(
    "Mean SHAP Importance"
)

plt.title(
    "Top 20 TNBC Biomarkers"
)

plt.tight_layout()

plt.savefig(
    "../figures/top20_biomarkers.png",
    dpi=300
)

print("Top20 Biomarker Plot Saved")
