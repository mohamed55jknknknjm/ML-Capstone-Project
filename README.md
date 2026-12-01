# ML Capstone Project

End-to-end machine learning pipeline on the California Housing dataset: data inspection, cleaning, EDA, and three models (regression, classification, clustering).

Final report: [project_report.pdf](project_report.pdf)

Google Colab notebook: [Open in Colab](https://colab.research.google.com/drive/1MUQK7G667p3wZSYHFcFOc-IIOqX6hK0Y?usp=sharing)

## Dataset

California Housing (Kaggle), 20,640 rows and 10 columns. Each row is a census block group.

- Target for regression: `median_house_value`
- Categorical feature: `ocean_proximity` (one-hot encoded)
- Missing values: 207 in `total_bedrooms` (median imputation)
- Raw file: `data/housing.csv`

## Project Structure

```
ML-Capstone-Project/
├── data/
│   └── housing.csv
├── notebooks/
│   └── ml_capstone.ipynb
├── results/
│   ├── housing_with_clusters.csv
│   └── cluster_profile.csv
├── requirements.txt
├── README.md
└── project_report.pdf
```

## How to Run

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/ml_capstone.ipynb
```

Run all cells from top to bottom. The notebook reads `../data/housing.csv` and writes its outputs to `../results/`.

## Pipeline

1. Load and inspect the data, check types and missing values
2. Outlier detection with box plots
3. One-hot encoding of `ocean_proximity`
4. 80/20 train/test split (`random_state=42`)
5. Imputation and standard scaling inside scikit-learn pipelines
6. Models:
   - Regression: Linear Regression
   - Classification: Logistic Regression (target = 1 if house value is at or above the training median)
   - Clustering: K-Means (K chosen with the Elbow Method, log-transformed and scaled features)

## Results

| Task | Model | Result |
|---|---|---|
| Regression | Linear Regression | MSE = 4.91e9, RMSE = 70,059, R² = 0.625 |
| Classification | Logistic Regression | Accuracy = 0.833, Precision = 0.836, Recall = 0.826 |
| Clustering | K-Means | K = 5 (Elbow), Silhouette = 0.248 |

Confusion matrix (classification): TN = 1746, FP = 332, FN = 357, TP = 1693.

## Notes and Limitations

- `median_house_value` is capped at 500,001 (965 rows), which limits how well the models handle expensive areas.
- The classification target is derived from `median_house_value` because the dataset has no natural binary label.
