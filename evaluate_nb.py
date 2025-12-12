# evaluate_nb.py
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

# load predictions/results (if you already have y_test and y_pred in memory you can skip CSV load)
y_test = pd.read_csv("y_test.csv").values.ravel()
y_pred = pd.read_csv("y_pred.csv").values.ravel() if False else None

# If you didn't save y_pred earlier, load and compute it as below:
# (Uncomment this block if you want a self-contained run)
"""
from naive_bayes_scratch import NaiveBayesScratch
X_train = pd.read_csv("X_train.csv").values
y_train = pd.read_csv("y_train.csv").values.ravel()
X_test = pd.read_csv("X_test.csv").values
y_test = pd.read_csv("y_test.csv").values.ravel()

model = NaiveBayesScratch()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
"""

# If y_pred is still None but you have a file of predictions, load it:
if y_pred is None:
    # If you haven't saved y_pred earlier, compute it by importing your training file above.
    # For convenience, try to recompute predictions by running the model again:
    from naive_bayes_scratch import NaiveBayesScratch
    X_train = pd.read_csv("X_train.csv").values
    y_train = pd.read_csv("y_train.csv").values.ravel()
    X_test = pd.read_csv("X_test.csv").values
    y_test = pd.read_csv("y_test.csv").values.ravel()

    model = NaiveBayesScratch()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

# --- Metrics ---
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
cm = confusion_matrix(y_test, y_pred)

print("Accuracy :", acc)
print("Precision:", prec)
print("Recall   :", rec)
print("F1-score :", f1)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, digits=4, zero_division=0))

# --- Confusion Matrix Plot ---
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.title("Confusion Matrix")
plt.xticks([0.5, 1.5], ["0 (No)", "1 (Yes)"])
plt.yticks([0.5, 1.5], ["0 (No)", "1 (Yes)"])
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

# --- Predicted vs Actual distribution ---
pd.Series(y_test).value_counts().sort_index().plot(kind="bar", width=0.35, position=0, label="Actual")
pd.Series(y_pred).value_counts().sort_index().plot(kind="bar", width=0.35, position=1, label="Predicted")
plt.legend()
plt.xticks([0,1], ["0 (No)", "1 (Yes)"])
plt.title("Class distribution: Actual vs Predicted")
plt.savefig("predicted_vs_actual.png", dpi=150)
plt.show()
