# Explainable AI-Based Biomarker Discovery in Triple-Negative Breast Cancer (TNBC)

## Project Overview

This project develops an Explainable AI framework for identifying transcriptomic biomarkers associated with Triple-Negative Breast Cancer (TNBC).

The workflow integrates differential expression analysis, machine learning classification, and SHAP explainability to identify biologically relevant biomarkers from publicly available transcriptomic datasets.

---

## Dataset

* Dataset: GSE76250
* Platform: GPL17586
* Total Samples: 198
* TNBC Samples: 165
* Normal Samples: 33

---

## Workflow

TNBC Dataset

↓

Differential Expression Analysis (Limma)

↓

544 Significant Biomarkers

↓

Feature Selection

↓

XGBoost Classification

↓

SHAP Explainability

↓

Biomarker Discovery

---

## Results

### Differential Expression Analysis

* Total Features Analyzed: 70,523
* Significant Biomarkers: 544

### Machine Learning Performance

* Model: XGBoost
* Accuracy: 92.5%
* ROC-AUC: 0.944

### Explainable AI

SHAP was used to identify transcriptomic features contributing most strongly to TNBC classification.

---

## Technologies Used

* Python
* R
* Limma
* XGBoost
* SHAP
* GEOquery
* Pandas
* Scikit-learn
* Matplotlib

---

## Project Structure

TNBC_XAI_Project/

├── scripts/

├── figures/
x
├── results/

├── README.md

└── .gitignore

---

## Generated Figures

* Volcano Plot
* ROC Curve
* Confusion Matrix
* SHAP Summary Plot
* Top 20 Biomarker Plot

---
## Visualizations

### PCA Plot

![PCA Plot](figures/PCA_plot.png)

### Volcano Plot

![Volcano Plot](figures/volcano_plot.png)

### ROC Curve

![ROC Curve](figures/roc_curve.png)

### Confusion Matrix

![Confusion Matrix](figures/confusion_matrix.png)

### SHAP Summary Plot

![SHAP Summary](figures/shap_summary.png)

### Top 20 Biomarkers

![Top Biomarkers](figures/top20_biomarkers.png)

## Author

Akshay Magadum

M.Tech Bioinformatics

Indian Institute of Information Technology Allahabad

