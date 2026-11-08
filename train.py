"""
Training Script for Handwritten English Character Recognition Model.
Trains a Convolutional Neural Network on augmented handwriting samples,
evaluates test accuracy, and exports both Keras .keras model and ultra-fast
NumPy .npz weights for zero-overhead inference.
"""

import os
import argparse
import numpy as np
from dataset_generator import generate_dataset
from model import NUM_CLASSES


def build_compact_cnn(input_shape=(28, 28, 1), num_classes=NUM_CLASSES):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Input(shape=input_shape),

        # Conv Block 1: (28, 28, 1) -> Conv -> (26, 26, 16) -> Pool -> (13, 13, 16)
        layers.Conv2D(16, (3, 3), activation='relu', name='conv1'),
        layers.MaxPooling2D(pool_size=(2, 2), name='pool1'),
        layers.Dropout(0.15),

        # Conv Block 2: (13, 13, 16) -> Conv -> (11, 11, 32) -> Pool -> (5, 5, 32)
        layers.Conv2D(32, (3, 3), activation='relu', name='conv2'),
        layers.MaxPooling2D(pool_size=(2, 2), name='pool2'),
        layers.Dropout(0.2),

        # Classifier: Flatten (800) -> Dense (128) -> Dense (num_classes)
        layers.Flatten(name='flatten'),
        layers.Dense(128, activation='relu', name='dense1'),
        layers.Dropout(0.35),
        layers.Dense(num_classes, activation='softmax', name='dense2')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.5e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def train_and_export(samples_per_class=120, epochs=15, batch_size=64):
    print("=" * 65)
    print("  HANDWRITTEN ENGLISH AI MODEL TRAINING & EXPORT PIPELINE  ")
    print("=" * 65)
    print(f"Generating synthetic handwriting dataset ({samples_per_class} per class x {NUM_CLASSES} classes)...")

    X, y = generate_dataset(samples_per_class=samples_per_class)
    total_samples = len(X)
    split_idx = int(0.85 * total_samples)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_val, y_val = X[split_idx:], y[split_idx:]

    print(f"Dataset generated: {len(X_train)} training samples, {len(X_val)} validation samples.")
    print("Building CNN Model Architecture...")

    model = build_compact_cnn()
    model.summary()

    print(f"\nTraining for {epochs} epochs (Batch Size: {batch_size})...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print("\n" + "=" * 65)
    print(f"Training Complete! Final Validation Accuracy: {val_acc * 100:.2f}% (Loss: {val_loss:.4f})")
    print("=" * 65)

    # Ensure output directory exists
    base_dir = os.path.dirname(os.path.abspath(__file__))
    weights_dir = os.path.join(base_dir, 'weights')
    os.makedirs(weights_dir, exist_ok=True)

    # 1. Save Keras model
    keras_path = os.path.join(weights_dir, 'handwriting_cnn.keras')
    model.save(keras_path)
    print(f"Saved Keras model to: {keras_path}")

    # 2. Extract weights for pure-NumPy inference
    conv1 = model.get_layer('conv1').get_weights()
    conv2 = model.get_layer('conv2').get_weights()
    dense1 = model.get_layer('dense1').get_weights()
    dense2 = model.get_layer('dense2').get_weights()

    weights_dict = {
        'conv1_w': conv1[0],
        'conv1_b': conv1[1],
        'conv2_w': conv2[0],
        'conv2_b': conv2[1],
        'dense1_w': dense1[0],
        'dense1_b': dense1[1],
        'dense2_w': dense2[0],
        'dense2_b': dense2[1],
    }

    npz_path = os.path.join(weights_dir, 'handwriting_cnn.npz')
    np.savez_compressed(npz_path, **weights_dict)
    print(f"Saved Ultra-Fast NumPy weights to: {npz_path}")
    print("Ready for real-time inference!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Handwritten English AI Recognition Model")
    parser.add_argument('--samples', type=int, default=80, help="Samples per character class (default: 80)")
    parser.add_argument('--epochs', type=int, default=12, help="Training epochs (default: 12)")
    parser.add_argument('--batch-size', type=int, default=64, help="Batch size (default: 64)")
    args = parser.parse_args()

    train_and_export(samples_per_class=args.samples, epochs=args.epochs, batch_size=args.batch_size)
