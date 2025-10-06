"""
preprocess_data.py
Author: Alex Leet

This file contains helper functions to load and prepare image data
for the Traffic Sign Recognition project.

It reads the image paths and labels from a CSV file (like Train.csv or Test.csv),
loads the corresponding images from folders, resizes them to a standard size,
and normalizes the pixel values to the range [0, 1].

It also provides a function to one-hot encode the class labels,
which is required for training most machine learning models.

Example:
- A row in the CSV like "Train/00012.png" with ClassId 14 will be converted
  into a 32x32 image array and a one-hot vector for class 14.
"""

import os
import cv2
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelBinarizer

def load_data(csv_path, base_dir, image_size=(32, 32)):
    """
    Loads image data from a CSV file and prepares it for training/testing.

    Parameters:
        csv_path (str): Path to the CSV file with image paths and labels.
        base_dir (str): Folder that contains the Train/Test image folders.
        image_size (tuple): Target size for each image (default is 32x32).

    Returns:
        X (np.array): List of resized, normalized image data.
        y (np.array): List of matching class labels.
    """
    df = pd.read_csv(csv_path)
    X = []
    y = []

    for _, row in df.iterrows():
        image_path = os.path.join(base_dir, row['Path'])
        img = cv2.imread(image_path)

        if img is None:
            print(f"Warning: Couldn't load image at {image_path}")
            continue

        img = cv2.resize(img, image_size)
        img = img / 255.0
        X.append(img)
        y.append(row['ClassId'])

    return np.array(X), np.array(y)

def one_hot_encode(y):
    """
    Converts numeric labels into one-hot encoded vectors.

    Parameters:
        y (np.array): Numeric class labels (e.g., [0, 1, 2]).

    Returns:
        y_encoded (np.array): One-hot encoded labels.
        encoder (LabelBinarizer): The encoder used (for reuse on other sets).
    """
    encoder = LabelBinarizer()
    y_encoded = encoder.fit_transform(y)
    return y_encoded, encoder

if __name__ == "__main__":
    train_csv = "data/Train.csv"
    base_dir = "data"

    X, y = load_data(train_csv, base_dir)
    y_encoded, encoder = one_hot_encode(y)

    print(f"Images loaded: {X.shape}")
    print(f"Labels shape: {y_encoded.shape}")
    print(f"Number of classes: {len(encoder.classes_)}")
