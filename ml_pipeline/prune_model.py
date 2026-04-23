"""
Sentinel-Pose — Model Pruning Pipeline
=======================================
Demonstrates structured pruning to reduce model complexity:
- Removes redundant weights/neurons that contribute minimally to output
- Uses TensorFlow Model Optimization Toolkit
- Compares sparsity levels (50%, 70%, 90%) vs model size and accuracy

Pruning removes weights that are close to zero, making the model "lighter"
while preserving the most important learned features.
"""

import os
import time
import numpy as np
import tensorflow as tf
from pathlib import Path
from tabulate import tabulate

try:
    import tensorflow_model_optimization as tfmot
    HAS_TFMOT = True
except ImportError:
    HAS_TFMOT = False
    print("⚠ tensorflow_model_optimization not installed.")
    print("  Install with: pip install tensorflow-model-optimization")

OUTPUT_DIR = Path(__file__).parent / "pruned_models"
OUTPUT_DIR.mkdir(exist_ok=True)


def create_pose_model(input_shape=(256, 256, 3)):
    """
    Create a pose estimation model architecture.
    In production, this would be MoveNet or a custom model.
    For demonstration, we create a representative CNN architecture.
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        
        # Feature extraction backbone
        tf.keras.layers.Conv2D(32, 3, strides=2, padding='same', activation='relu', name='conv1'),
        tf.keras.layers.BatchNormalization(name='bn1'),
        tf.keras.layers.Conv2D(64, 3, strides=2, padding='same', activation='relu', name='conv2'),
        tf.keras.layers.BatchNormalization(name='bn2'),
        tf.keras.layers.Conv2D(128, 3, strides=2, padding='same', activation='relu', name='conv3'),
        tf.keras.layers.BatchNormalization(name='bn3'),
        tf.keras.layers.Conv2D(256, 3, strides=2, padding='same', activation='relu', name='conv4'),
        tf.keras.layers.BatchNormalization(name='bn4'),
        tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu', name='conv5'),
        tf.keras.layers.BatchNormalization(name='bn5'),
        
        # Keypoint prediction head
        tf.keras.layers.GlobalAveragePooling2D(name='global_pool'),
        tf.keras.layers.Dense(256, activation='relu', name='fc1'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation='relu', name='fc2'),
        tf.keras.layers.Dense(17 * 3, name='output'),  # 17 keypoints × (x, y, confidence)
        tf.keras.layers.Reshape((17, 3), name='reshape')
    ])
    
    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )
    
    return model


def generate_synthetic_data(num_samples=500, input_shape=(256, 256, 3)):
    """Generate synthetic training data for demonstration."""
    print("  Generating synthetic training data...")
    X = np.random.randint(0, 256, size=(num_samples, *input_shape)).astype(np.float32) / 255.0
    # Random keypoint positions normalized to [0, 1]
    y = np.random.rand(num_samples, 17, 3).astype(np.float32)
    y[:, :, 2] = np.clip(y[:, :, 2], 0.5, 1.0)  # Confidence scores mostly high
    return X, y


def apply_pruning(model, target_sparsity, epochs=5):
    """
    Apply magnitude-based weight pruning to achieve target sparsity.
    
    Sparsity = fraction of weights that are zero.
    e.g., 70% sparsity means 70% of weights are zero → smaller model when compressed.
    """
    if not HAS_TFMOT:
        print("  ⚠ Skipping pruning (tensorflow_model_optimization not available)")
        return model
    
    print(f"\n  Applying pruning with target sparsity: {target_sparsity*100:.0f}%")
    
    # Configure pruning schedule
    pruning_params = {
        'pruning_schedule': tfmot.sparsity.keras.PolynomialDecay(
            initial_sparsity=0.0,
            final_sparsity=target_sparsity,
            begin_step=0,
            end_step=epochs * 50  # steps
        )
    }
    
    # Apply pruning to the model
    pruned_model = tfmot.sparsity.keras.prune_low_magnitude(model, **pruning_params)
    
    pruned_model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )
    
    return pruned_model


def train_and_evaluate(model, X_train, y_train, X_test, y_test, epochs=5, callbacks=None):
    """Train model and return evaluation metrics."""
    cb = callbacks or []
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=32,
        validation_split=0.2,
        verbose=0,
        callbacks=cb
    )
    
    loss, mae = model.evaluate(X_test, y_test, verbose=0)
    return loss, mae, history


def export_to_tflite(model, output_path, is_pruned=False):
    """Export model to TFLite format."""
    if is_pruned and HAS_TFMOT:
        # Strip pruning wrappers before conversion
        model = tfmot.sparsity.keras.strip_pruning(model)
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    tflite_model = converter.convert()
    
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    return os.path.getsize(output_path) / (1024 * 1024)


def count_nonzero_weights(model):
    """Count total and non-zero weights in the model."""
    total = 0
    nonzero = 0
    for weight in model.trainable_weights:
        w = weight.numpy()
        total += w.size
        nonzero += np.count_nonzero(w)
    return total, nonzero


def run_pruning_pipeline():
    """Execute the full pruning pipeline."""
    print("\n" + "="*60)
    print("  SENTINEL-POSE — Model Pruning Pipeline")
    print("  Reducing Model Complexity via Weight Sparsification")
    print("="*60)
    
    input_shape = (256, 256, 3)
    
    # Generate data
    print("\n[1/6] Preparing data...")
    X, y = generate_synthetic_data(500, input_shape)
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    print(f"  ✓ Training: {len(X_train)} samples, Test: {len(X_test)} samples")
    
    # Train baseline model
    print("\n[2/6] Training baseline (dense) model...")
    baseline_model = create_pose_model(input_shape)
    baseline_loss, baseline_mae, _ = train_and_evaluate(
        baseline_model, X_train, y_train, X_test, y_test, epochs=3
    )
    total_w, nonzero_w = count_nonzero_weights(baseline_model)
    print(f"  ✓ Baseline MAE: {baseline_mae:.4f}")
    print(f"  ✓ Total weights: {total_w:,}")
    print(f"  ✓ Non-zero weights: {nonzero_w:,} ({nonzero_w/total_w*100:.1f}%)")
    
    baseline_path = str(OUTPUT_DIR / "baseline_dense.tflite")
    baseline_size = export_to_tflite(baseline_model, baseline_path)
    print(f"  ✓ TFLite size: {baseline_size:.2f} MB")
    
    results = [[
        "Baseline (Dense)", "0%",
        f"{total_w:,}", f"{nonzero_w:,}",
        f"{baseline_mae:.4f}", f"{baseline_size:.2f} MB", "1.0x"
    ]]
    
    # Test different sparsity levels
    sparsity_levels = [0.50, 0.70, 0.90]
    
    for i, sparsity in enumerate(sparsity_levels):
        step = i + 3
        print(f"\n[{step}/6] Pruning at {sparsity*100:.0f}% sparsity...")
        
        # Fresh model for each sparsity level
        model = create_pose_model(input_shape)
        
        # Apply pruning
        pruned_model = apply_pruning(model, sparsity, epochs=5)
        
        if HAS_TFMOT:
            callbacks = [tfmot.sparsity.keras.UpdatePruningStep()]
        else:
            callbacks = []
        
        # Train pruned model
        loss, mae, _ = train_and_evaluate(
            pruned_model, X_train, y_train, X_test, y_test,
            epochs=5, callbacks=callbacks
        )
        
        total_w, nonzero_w = count_nonzero_weights(pruned_model)
        actual_sparsity = 1 - (nonzero_w / total_w) if total_w > 0 else 0
        
        # Export
        label = f"pruned_{int(sparsity*100)}"
        tflite_path = str(OUTPUT_DIR / f"{label}.tflite")
        size = export_to_tflite(pruned_model, tflite_path, is_pruned=True)
        size_reduction = baseline_size / size if size > 0 else 0
        
        print(f"  ✓ Actual sparsity: {actual_sparsity*100:.1f}%")
        print(f"  ✓ MAE: {mae:.4f} (baseline: {baseline_mae:.4f})")
        print(f"  ✓ TFLite size: {size:.2f} MB ({size_reduction:.1f}x reduction)")
        
        results.append([
            f"Pruned ({int(sparsity*100)}%)",
            f"{actual_sparsity*100:.1f}%",
            f"{total_w:,}", f"{nonzero_w:,}",
            f"{mae:.4f}", f"{size:.2f} MB", f"{size_reduction:.1f}x"
        ])
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"  Pruning Results Summary")
    print(f"{'='*60}\n")
    
    headers = ["Model", "Sparsity", "Total Weights", "Non-Zero", "MAE", "TFLite Size", "Reduction"]
    print(tabulate(results, headers=headers, tablefmt="grid"))
    
    print(f"\n  Key Insight: As sparsity increases, model size decreases but")
    print(f"  accuracy (MAE) may degrade. The sweet spot is typically 50-70%")
    print(f"  sparsity, where significant compression is achieved with minimal")
    print(f"  accuracy loss.")
    
    print(f"\n  Output directory: {OUTPUT_DIR}")
    for f in OUTPUT_DIR.glob("*.tflite"):
        print(f"    → {f.name} ({os.path.getsize(f) / (1024*1024):.2f} MB)")
    
    print(f"\n{'='*60}")
    print(f"  ✓ Pruning pipeline complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    run_pruning_pipeline()
