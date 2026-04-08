# Task 1: Iris Flower Classification

Classify iris flowers into **Setosa**, **Versicolor**, and **Virginica**
using petal and sepal measurements.

---

## Project Structure

```
iris_classification/
├── iris_classification.py      # Complete Python script
├── iris_classification.ipynb   # Jupyter Notebook version
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Python script
```bash
python iris_classification.py
```

### 3. Or open the Jupyter Notebook
```bash
jupyter notebook iris_classification.ipynb
```

---

## What the Code Does

| Step | Description |
|------|-------------|
| 1    | Load the Iris dataset from scikit-learn |
| 2    | Visualise with pair plot, histograms, heatmap, scatter |
| 3    | Split into 80% train / 20% test |
| 4    | Scale features using StandardScaler |
| 5    | Train Logistic Regression, KNN, Decision Tree |
| 6    | Evaluate with accuracy, precision, confusion matrix |
| 7    | Predict species for a new flower sample |

---

## Output Files Generated

After running `iris_classification.py`, the following PNG files are saved:

- `pair_plot.png` — pairwise feature scatter plots coloured by species
- `histograms.png` — distribution of each feature per species
- `correlation_heatmap.png` — feature correlation matrix
- `scatter_petal.png` — petal length vs petal width (best separator)
- `confusion_matrix.png` — predicted vs actual for the best model
- `accuracy_comparison.png` — bar chart comparing all 3 classifiers

---

## Dataset

| Property | Value |
|----------|-------|
| Source   | UCI ML Repository / scikit-learn |
| Samples  | 150 (50 per class) |
| Features | Sepal length, sepal width, petal length, petal width |
| Classes  | Setosa, Versicolor, Virginica |

---

## Typical Results

| Model               | Accuracy |
|---------------------|----------|
| Logistic Regression | ~97%     |
| K-Nearest Neighbors | ~97%     |
| Decision Tree       | ~97%     |

> Setosa is perfectly separable. Versicolor and Virginica have slight
> overlap in feature space, leading to occasional misclassification.

---

## Skills Demonstrated

- Numeric data analysis with pandas
- Data visualisation with matplotlib & seaborn
- Classification modelling with scikit-learn
- Train-test splitting and feature scaling
- Model evaluation using accuracy, precision, confusion matrix
