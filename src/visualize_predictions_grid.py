"""
visualize_predictions_grid.py
----------------------------------
Creates a grid showing model predictions vs. true labels for random test images.
"""

import os
import random
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt


try:
    import cv2
    _UPSCALE_BACKEND = "cv2"
except Exception:
    from PIL import Image
    _UPSCALE_BACKEND = "pil"

from tensorflow.keras.models import load_model
from src.preprocess_data import load_data


# ---------------------------------------------------------------------------
# 1) Paths / settings
# ---------------------------------------------------------------------------
MODEL_PATH = "models/traffic_sign_model_augmented.keras"
TEST_CSV = "data/Test.csv"
DATA_DIR = "data"
SIGNNAMES_CSV = "data/signnames.csv"
OUTPUT_PATH = "outputs/prediction_samples_grid.png"

NUM_SAMPLES = 12
DISPLAY_SIZE = 128  # upscale each small test image to 128x128 for clarity


# ---------------------------------------------------------------------------
# 2) Utilities
# ---------------------------------------------------------------------------
def upscale_nearest(img: np.ndarray, size: int = DISPLAY_SIZE) -> np.ndarray:
    """Upscale HxWxC image to size×size using nearest-neighbor (crisp, no blur)."""
    if _UPSCALE_BACKEND == "cv2":
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)
    im = Image.fromarray(img)
    im = im.resize((size, size), resample=Image.NEAREST)
    return np.asarray(im)


# ---------------------------------------------------------------------------
# 3) Main
# ---------------------------------------------------------------------------
def main():
    print("Loading model and class names...")
    model = load_model(MODEL_PATH)

    signnames_df = pd.read_csv(SIGNNAMES_CSV)
    class_map = signnames_df.set_index("ClassId")["SignName"].to_dict()

    print("Loading test data...")
    X_test, y_test = load_data(TEST_CSV, DATA_DIR)

    # Select random test samples and predict
    rng = random.Random(42)
    indices = rng.sample(range(len(X_test)), NUM_SAMPLES)
    X_subset = X_test[indices]
    y_true = y_test[indices]

    y_pred_probs = model.predict(X_subset, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Plot prediction grid
    plt.style.use("default")
    mpl.rcParams.update({
        "axes.titlesize": 10,
        "font.size": 9,
        "axes.edgecolor": "#333",
        "axes.linewidth": 0.6
    })

    rows, cols = 3, 4
    plt.figure(figsize=(12, 9))
    plt.suptitle("Model Predictions on Random Test Images", fontsize=14, fontweight="bold")

    for i in range(NUM_SAMPLES):
        img = X_subset[i]
        img_display = upscale_nearest(img, DISPLAY_SIZE)

        true_label = class_map[y_true[i]]
        pred_label = class_map[y_pred[i]]
        correct = (y_true[i] == y_pred[i])

        ax = plt.subplot(rows, cols, i + 1)
        ax.imshow(img_display, interpolation="nearest")
        ax.axis("off")

        color = "green" if correct else "red"
        symbol = "✓" if correct else "✗"
        ax.set_title(f"{pred_label}\n(True: {true_label}) {symbol}",
                     fontsize=9, color=color, fontweight="semibold")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300)
    plt.show()

    print(f"✅ Prediction grid saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
