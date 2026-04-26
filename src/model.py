"""
Model: CNN architecture using MobileNetV2 transfer learning
for drowsy vs non-drowsy binary classification.
"""
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from src.config import IMG_SIZE, DENSE_1, DENSE_2, DROPOUT_1, DROPOUT_2, FINE_TUNE_LAYERS


def build_model(fine_tune=False):
    """
    Build a CNN model using MobileNetV2 as the backbone.

    Architecture:
        MobileNetV2 (pretrained on ImageNet, frozen or partially unfrozen)
        → GlobalAveragePooling2D
        → Dense(256, ReLU) → Dropout(0.5)
        → Dense(128, ReLU) → Dropout(0.3)
        → Dense(1, Sigmoid)  [Binary classification]

    Args:
        fine_tune: If True, unfreeze the last FINE_TUNE_LAYERS of MobileNetV2

    Returns:
        Compiled Keras model
    """
    # Load MobileNetV2 base (no top classification layer)
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
    )

    # Freeze/unfreeze base layers
    if fine_tune:
        # Unfreeze the last N layers for fine-tuning
        for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
            layer.trainable = False
        for layer in base_model.layers[-FINE_TUNE_LAYERS:]:
            layer.trainable = True
        print(f"  Fine-tuning: Last {FINE_TUNE_LAYERS} layers unfrozen")
    else:
        # Freeze all base layers
        base_model.trainable = False
        print("  Base model: All layers frozen")

    # Build custom classification head
    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = base_model(inputs, training=fine_tune)
    x = layers.GlobalAveragePooling2D()(x)
    
    # Removed L2 regularizer because it caused weights to collapse to 0
    x = layers.Dense(DENSE_1, activation="relu", name="dense_1")(x)
    x = layers.Dropout(DROPOUT_1, name="dropout_1")(x)
    
    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = Model(inputs=inputs, outputs=outputs, name="DrowsinessDetector_CNN")

    return model


def get_model_summary(model):
    """Return model summary as a string."""
    summary_lines = []
    model.summary(print_fn=lambda x: summary_lines.append(x))
    return "\n".join(summary_lines)


if __name__ == "__main__":
    # Build and display model
    model = build_model(fine_tune=False)
    model.summary()
    print(f"\nTotal params: {model.count_params():,}")
