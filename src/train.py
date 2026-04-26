"""
Training script: Two-phase training with MobileNetV2.
Phase 1: Frozen base (feature extraction)
Phase 2: Fine-tuning last 30 layers
"""
import os
import json
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from src.config import (
    MODEL_PATH, HISTORY_PATH, OUTPUTS_DIR,
    EPOCHS_PHASE1, EPOCHS_PHASE2,
    LEARNING_RATE_PHASE1, LEARNING_RATE_PHASE2,
    FINE_TUNE_LAYERS
)
from src.model import build_model
from src.data_loader import create_data_generators


def train():
    """
    Train the drowsiness detection CNN in two phases.
    """
    print("=" * 60)
    print("  Drowsiness Detection Model Training")
    print("=" * 60)

    # Load data
    print("\n[1/4] Loading data...")
    train_gen, val_gen, class_weights = create_data_generators()

    if train_gen.samples == 0:
        print("[ERROR] No training data found! Run data_extractor.py first.")
        return None

    # ──────────────────────────────────────────
    # Phase 1: Train with frozen base
    # ──────────────────────────────────────────
    print(f"\n[2/4] Phase 1: Training with frozen MobileNetV2 base ({EPOCHS_PHASE1} epochs)...")
    model = build_model(fine_tune=False)

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE_PHASE1),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    callbacks_p1 = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
        ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1)
    ]

    history_p1 = model.fit(
        train_gen,
        epochs=EPOCHS_PHASE1,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=callbacks_p1,
        verbose=1
    )

    # ──────────────────────────────────────────
    # Phase 2: Fine-tune last layers
    # ──────────────────────────────────────────
    print(f"\n[3/4] Phase 2: Fine-tuning last {FINE_TUNE_LAYERS} layers ({EPOCHS_PHASE2} epochs)...")

    # Unfreeze last N layers of the base model
    base_model = model.layers[1]  # MobileNetV2 is the second layer
    for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False
    for layer in base_model.layers[-FINE_TUNE_LAYERS:]:
        layer.trainable = True

    # Re-compile with lower learning rate
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE_PHASE2),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    callbacks_p2 = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
        ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1)
    ]

    history_p2 = model.fit(
        train_gen,
        epochs=EPOCHS_PHASE2,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=callbacks_p2,
        verbose=1
    )

    # ──────────────────────────────────────────
    # Save combined history
    # ──────────────────────────────────────────
    print("\n[4/4] Saving model and training history...")

    # Combine histories from both phases
    combined_history = {}
    for key in history_p1.history:
        combined_history[key] = history_p1.history[key] + history_p2.history[key]

    # Convert numpy values to Python floats for JSON serialization
    serializable_history = {}
    for key, values in combined_history.items():
        serializable_history[key] = [float(v) for v in values]

    with open(HISTORY_PATH, "w") as f:
        json.dump(serializable_history, f, indent=2)

    # Final save
    model.save(MODEL_PATH)

    # Print final results
    final_train_acc = combined_history["accuracy"][-1]
    final_val_acc = combined_history["val_accuracy"][-1]
    final_train_loss = combined_history["loss"][-1]
    final_val_loss = combined_history["val_loss"][-1]

    print(f"\n{'='*60}")
    print(f"  Training Complete!")
    print(f"{'='*60}")
    print(f"  Final Training Accuracy:   {final_train_acc:.4f}")
    print(f"  Final Validation Accuracy: {final_val_acc:.4f}")
    print(f"  Final Training Loss:       {final_train_loss:.4f}")
    print(f"  Final Validation Loss:     {final_val_loss:.4f}")
    print(f"  Model saved to:            {MODEL_PATH}")
    print(f"  History saved to:          {HISTORY_PATH}")

    return model, combined_history


if __name__ == "__main__":
    train()
