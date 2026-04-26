"""
Data Loader: Creates TensorFlow data generators with augmentation
for training and validation.
"""
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from src.config import (
    EXTRACTED_FRAMES_DIR, IMG_SIZE, BATCH_SIZE, VALIDATION_SPLIT
)


def create_data_generators():
    """
    Create training and validation data generators with augmentation.
    Returns (train_generator, val_generator, class_weights_dict)
    """
    # Training generator with augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        zoom_range=0.1,
        fill_mode="nearest",
        validation_split=VALIDATION_SPLIT
    )

    # Validation generator — only rescaling
    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=VALIDATION_SPLIT
    )

    # Training set
    train_generator = train_datagen.flow_from_directory(
        EXTRACTED_FRAMES_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="training",
        shuffle=True,
        seed=42
    )

    # Validation set
    val_generator = val_datagen.flow_from_directory(
        EXTRACTED_FRAMES_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="validation",
        shuffle=False,
        seed=42
    )

    # Compute class weights for imbalanced data
    class_counts = train_generator.classes
    import numpy as np
    n_drowsy = np.sum(class_counts == 0)  # 'drowsy' folder comes first alphabetically
    n_non_drowsy = np.sum(class_counts == 1)
    total = n_drowsy + n_non_drowsy

    if n_drowsy > 0 and n_non_drowsy > 0:
        class_weights = {
            0: total / (2.0 * n_drowsy),
            1: total / (2.0 * n_non_drowsy)
        }
    else:
        class_weights = {0: 1.0, 1: 1.0}

    print(f"\n  Class mapping:  {train_generator.class_indices}")
    print(f"  Training samples:   {train_generator.samples}")
    print(f"  Validation samples: {val_generator.samples}")
    print(f"  Class weights:      {class_weights}")

    return train_generator, val_generator, class_weights


def create_test_generator(test_dir):
    """
    Create a test data generator (no augmentation, no split).
    """
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False
    )

    return test_generator


if __name__ == "__main__":
    train_gen, val_gen, weights = create_data_generators()
    print(f"\nTrain batches: {len(train_gen)}")
    print(f"Val batches:   {len(val_gen)}")
