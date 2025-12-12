import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from naive_bayes_scratch import NaiveBayesScratch

# Load datasets
X_train = pd.read_csv("X_train.csv").values
y_train = pd.read_csv("y_train.csv").values.ravel()

X_test = pd.read_csv("X_test.csv").values
y_test = pd.read_csv("y_test.csv").values.ravel()

# Train model
model = NaiveBayesScratch()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Save predictions for later use
pd.Series(y_pred).to_csv("y_pred.csv", index=False)

# -----------------------------------------------------
# 1. CONFUSION MATRIX VISUALIZATION
# -----------------------------------------------------
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title("Confusion Matrix")
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.xticks([0.5, 1.5], ["0 (No Diabetes)", "1 (Diabetes)"])
plt.yticks([0.5, 1.5], ["0 (No Diabetes)", "1 (Diabetes)"])
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

# -----------------------------------------------------
# 2. ACTUAL VS PREDICTED LABEL DISTRIBUTION
# -----------------------------------------------------
import numpy as np

actual_counts = pd.Series(y_test).value_counts().sort_index()
pred_counts = pd.Series(y_pred).value_counts().sort_index()

plt.figure(figsize=(7, 5))
bar_width = 0.35
x = np.arange(len(actual_counts))  # [0, 1]

plt.bar(x - bar_width/2, actual_counts, 
        width=bar_width, 
        label="Actual", 
        color="#4C72B0")  # blue

plt.bar(x + bar_width/2, pred_counts,
        width=bar_width, 
        label="Predicted", 
        color="#DD8452")  # orange

plt.xticks(x, ["0 (No Diabetes)", "1 (Diabetes)"])
plt.ylabel("Number of Samples")
plt.title("Class Distribution: Actual vs Predicted")
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted_colored.png", dpi=150)
plt.show()
