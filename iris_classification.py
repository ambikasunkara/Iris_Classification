# =============================================================
# Iris Flower Classification Web App — Streamlit
# =============================================================

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# ─────────────────────────────────────────────
# Streamlit Page Setup
# ─────────────────────────────────────────────
st.set_page_config(page_title="Iris Flower Classification", layout="wide")
st.title("🌸 Iris Flower Classification Web App")
st.write("Explore the dataset, classifier performance, and predict new samples interactively!")

# ─────────────────────────────────────────────
# Load Dataset
# ─────────────────────────────────────────────
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target_names[iris.target]

colors = {'setosa': '#1D9E75', 'versicolor': '#378ADD', 'virginica': '#D85A30'}
species_names = list(iris.target_names)

# ─────────────────────────────────────────────
# Sidebar — User Input for New Sample
# ─────────────────────────────────────────────
st.sidebar.header("Predict a New Flower")
sepal_length = st.sidebar.number_input("Sepal Length (cm)", 0.0, 10.0, 5.1)
sepal_width  = st.sidebar.number_input("Sepal Width (cm)", 0.0, 10.0, 3.5)
petal_length = st.sidebar.number_input("Petal Length (cm)", 0.0, 10.0, 1.4)
petal_width  = st.sidebar.number_input("Petal Width (cm)", 0.0, 10.0, 0.2)

# ─────────────────────────────────────────────
# Dataset Exploration
# ─────────────────────────────────────────────
st.subheader("Dataset Overview")
st.write(f"Shape: {df.shape[0]} samples × {df.shape[1]} columns")
st.write("First 5 rows of the dataset:")
st.dataframe(df.head())

st.subheader("Class Distribution")
st.bar_chart(df['species'].value_counts())

# Pair Plot (seaborn)
st.subheader("Pair Plot")
st.write("Pairwise relationships between features colored by species.")
fig_pair = sns.pairplot(df, hue='species', palette=colors, plot_kws={'alpha':0.7})
st.pyplot(fig_pair)

# Feature Histograms
st.subheader("Feature Distributions by Species")
fig_hist, axes = plt.subplots(2, 2, figsize=(10,7))
features = iris.feature_names
axes = axes.flatten()
for i, feat in enumerate(features):
    for species, color in colors.items():
        subset = df[df['species']==species][feat]
        axes[i].hist(subset, bins=15, alpha=0.6, color=color, label=species, edgecolor='white')
    axes[i].set_title(feat.replace(' (cm)','').title())
    axes[i].set_xlabel("Value (cm)")
    axes[i].set_ylabel("Count")
    axes[i].legend(fontsize=8)
st.pyplot(fig_hist)

# Correlation Heatmap
st.subheader("Feature Correlation Heatmap")
fig_corr, ax_corr = plt.subplots(figsize=(7,5))
corr = df.drop(columns='species').corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", mask=mask, linewidths=0.5, ax=ax_corr)
st.pyplot(fig_corr)

# Scatter Plot: Petal Length vs Petal Width
st.subheader("Petal Length vs Petal Width")
fig_scatter, ax_scat = plt.subplots(figsize=(8,5))
for species, color in colors.items():
    subset = df[df['species']==species]
    ax_scat.scatter(subset['petal length (cm)'], subset['petal width (cm)'],
                     label=species, color=color, alpha=0.75, edgecolors='white', s=60)
ax_scat.set_xlabel("Petal Length (cm)")
ax_scat.set_ylabel("Petal Width (cm)")
ax_scat.legend()
st.pyplot(fig_scatter)

# ─────────────────────────────────────────────
# Model Training
# ─────────────────────────────────────────────
X = iris.data
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=200, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree"      : DecisionTreeClassifier(max_depth=4, random_state=42),
}

results = {}
for name, clf in classifiers.items():
    clf.fit(X_train_scaled, y_train)
    y_pred = clf.predict(X_test_scaled)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    results[name] = {"model": clf, "predictions": y_pred, "accuracy": acc, "precision": prec}

# Accuracy Comparison Bar Chart
st.subheader("Classifier Accuracy Comparison")
fig_acc, ax_acc = plt.subplots(figsize=(7,4))
model_names = list(results.keys())
accuracies  = [results[k]["accuracy"]*100 for k in model_names]
bar_colors  = ['#1D9E75','#378ADD','#D85A30']
bars = ax_acc.bar(model_names, accuracies, color=bar_colors, edgecolor='white', width=0.5)
ax_acc.set_ylim(80, 102)
ax_acc.set_ylabel("Accuracy (%)")
for bar, val in zip(bars, accuracies):
    ax_acc.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4,f"{val:.1f}%", ha='center', va='bottom')
st.pyplot(fig_acc)

# Best Model Selection
best_name = max(results, key=lambda k: results[k]["accuracy"])
best_model = results[best_name]["model"]

# Confusion Matrix
st.subheader(f"Confusion Matrix — {best_name}")
fig_cm, ax_cm = plt.subplots(figsize=(6,5))
cm = confusion_matrix(y_test, results[best_name]["predictions"])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=species_names)
disp.plot(ax=ax_cm, colorbar=False, cmap='Blues')
st.pyplot(fig_cm)

# ─────────────────────────────────────────────
# Prediction on User Input
# ─────────────────────────────────────────────
if st.sidebar.button("Predict Species"):
    sample = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    sample_scaled = scaler.transform(sample)
    prediction = best_model.predict(sample_scaled)
    st.sidebar.success(f"Predicted Species: {species_names[prediction[0]].upper()}")