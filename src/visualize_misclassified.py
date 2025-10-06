"""
visualize_misclassified.py
Author: Alex Leet

Identifies and visualizes misclassified test images from the GTSRB dataset.

This script loads the trained model and test dataset, compares predictions to true labels,
and saves a grid of the first 25 misclassified images. Each image is labeled with the
actual and predicted traffic sign name.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from src.preprocess_data import load_data

# Set paths
test_csv = "data/Test.csv"
data_dir = "data"
model_path = "models/traffic_sign_model.keras"
signnames_csv = "data/signnames.csv"
output_path = "outputs/misclassified_samples.png"

# Load label names
def load_class_labels():
    df = pd.read_csv(signnames_csv)
    return dict(zip(df["ClassId"], df["SignName"]))

# Load model
print("Loading trained model...")
model = load_model(model_path)

# Load test data
print("Loading and preprocessing test images...")
X_test, y_test = load_data(test_csv, data_dir)
class_labels = load_class_labels()

# Predict class indices
print("Making predictions...")
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.array(y_test)

# Find misclassified indices
misclassified_idxs = np.where(y_pred != y_true)[0]
print(f"Total misclassified: {len(misclassified_idxs)}")

# Limit to first 25 misclassified for visualization
num_to_display = min(25, len(misclassified_idxs))
selected_idxs = misclassified_idxs[:num_to_display]

# Plot grid of misclassified images
plt.figure(figsize=(15, 15))
for i, idx in enumerate(selected_idxs):
    img = X_test[idx]
    true_label = class_labels[y_true[idx]]
    pred_label = class_labels[y_pred[idx]]
    plt.subplot(5, 5, i + 1)
    plt.imshow(img)
    plt.title(f"True: {true_label}\nPred: {pred_label}", fontsize=9)
    plt.axis("off")

plt.suptitle("Misclassified Traffic Signs", fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

# Save the grid image
os.makedirs("outputs", exist_ok=True)
plt.savefig(output_path, dpi=300, bbox_inches="tight")
print(f"Misclassified image grid saved to: {output_path}")
