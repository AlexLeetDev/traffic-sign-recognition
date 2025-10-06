"""
train_model.py
Author: Alex Leet

This script loads the traffic sign training data, splits it into
training and validation sets, builds a Convolutional Neural Network (CNN),
trains the model on the training data, and saves the trained model to a file.

The goal is to teach the model to recognize different traffic signs
based on image data from the GTSRB dataset.
"""

import os
import tensorflow as tf
from sklearn.model_selection import train_test_split
from src.preprocess_data import load_data, one_hot_encode

# Set file paths
train_csv = "data/Train.csv"
data_dir = "data"
model_path = "models/traffic_sign_model_augmented.keras"

# Load and preprocess training data
print("Loading and preparing training data...")
X, y = load_data(train_csv, data_dir)
y_encoded, encoder = one_hot_encode(y)

# Split into training and validation sets (80% train / 20% val)
X_train, X_val, y_train, y_val = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y
)

# Display data shapes
print(f"Training images: {X_train.shape}, Training labels: {y_train.shape}")
print(f"Validation images: {X_val.shape}, Validation labels: {y_val.shape}")

# Data augmentation and normalization for training data
train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,                   
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1
)

# Only normalization for validation data
val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)

# Create data generators
train_generator = train_datagen.flow(X_train, y_train, batch_size=64)
val_generator = val_datagen.flow(X_val, y_val, batch_size=64)

# Build the CNN model
def create_model(input_shape, num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# Initialize and summarize model
input_shape = (32, 32, 3)
num_classes = y_encoded.shape[1]
model = create_model(input_shape, num_classes)
model.summary()

# Early stopping callback to prevent overfitting
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=3, restore_best_weights=True
)

# Train the model
print("Training the model with data augmentation and normalization...")
model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=20,
    callbacks=[early_stop]
)

# Evaluate on validation data
val_loss, val_acc = model.evaluate(val_generator)
print(f"Validation Accuracy: {val_acc:.2f}")

# Save the model
os.makedirs("models", exist_ok=True)
model.save(model_path)
print(f"Model saved to: {model_path}")