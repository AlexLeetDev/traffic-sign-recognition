"""
evaluate_model.py
Author: Alex Leet

Evaluates a convolutional neural network trained on the
GTSRB (German Traffic Sign Recognition Benchmark) dataset.

The script measures the model's classification accuracy on the test set, generates a 
confusion matrix, and computes per-class accuracy to understand class-specific performance.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.metrics import confusion_matrix, accuracy_score
from tensorflow.keras.models import load_model
from src.preprocess_data import load_data

# Load human-readable class labels from signnames.csv
def load_class_labels(label_csv_path="data/signnames.csv"):
    df = pd.read_csv(label_csv_path)
    label_dict = dict(zip(df["ClassId"], df["SignName"]))
    return label_dict

# File paths
model_path = "models/traffic_sign_model_augmented.keras"
test_csv = "data/Test.csv"
data_dir = "data"
outputs_dir = "outputs"

# Load trained model
print("Loading trained model...")
model = load_model(model_path)

# Load and preprocess test data
print("Loading and preprocessing test images...")
X_test, y_test = load_data(test_csv, data_dir)

# Make predictions
print("Making predictions...")
y_pred_probs = model.predict(X_test, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)

# Evaluate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {accuracy:.2%}")

# Show sample predictions
print("\nSample predictions:")
for i in range(5):
    print(f"Actual: {y_test[i]}, Predicted: {y_pred[i]}")

# Load class names
class_labels = load_class_labels()
class_names = [class_labels[i] for i in sorted(class_labels)]

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Plot and save confusion matrix
plt.figure(figsize=(18, 15))
sns.heatmap(cm, annot=False, cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

# Ensure outputs folder exists
os.makedirs(outputs_dir, exist_ok=True)

# Save confusion matrix
conf_matrix_path = os.path.join(outputs_dir, "confusion_matrix_highres.png")
plt.savefig(conf_matrix_path, dpi=300, bbox_inches="tight")
plt.show()

# Per-class accuracy
total_by_class = Counter(y_test)
correct_by_class = Counter()
for true, pred in zip(y_test, y_pred):
    if true == pred:
        correct_by_class[true] += 1

# Save per-class accuracy to text file
txt_path = os.path.join(outputs_dir, "per_class_accuracy.txt")
with open(txt_path, "w") as f:
    f.write("Per-Class Accuracy:\n\n")
    for class_id in sorted(total_by_class):
        total = total_by_class[class_id]
        correct = correct_by_class.get(class_id, 0)
        acc = correct / total
        line = f"{class_id:2d} - {class_labels[class_id]:40s}: {acc:.2%}\n"
        f.write(line)

print(f"\nPer-class accuracy saved to: {txt_path}")

# Save per-class accuracy to CSV
csv_path = os.path.join(outputs_dir, "per_class_accuracy.csv")
csv_data = [
    {"ClassId": class_id,
     "SignName": class_labels[class_id],
     "Accuracy": correct_by_class.get(class_id, 0) / total_by_class[class_id]}
    for class_id in sorted(total_by_class)
]
df_acc = pd.DataFrame(csv_data)
df_acc.to_csv(csv_path, index=False)

print(f"Per-class accuracy saved to: {csv_path}")