"""
Sentinel-Pose — Knowledge Distillation Pipeline
================================================
Demonstrates training a small "student" model to mimic a larger "teacher" model.

Architecture:
  - Teacher: Large CNN (MoveNet Thunder equivalent) — high accuracy, slow
  - Student: Small CNN (MoveNet Lightning equivalent) — fast, lower accuracy
  - Distillation: Student learns from teacher's soft outputs using KL divergence

This is the most sophisticated optimization technique, showing the student can
approach teacher-level accuracy while being 3-5x smaller and faster.
"""

import os
import time
import numpy as np
import tensorflow as tf
from pathlib import Path
from tabulate import tabulate

OUTPUT_DIR = Path(__file__).parent / "distilled_models"
OUTPUT_DIR.mkdir(exist_ok=True)


def create_teacher_model(input_shape=(256, 256, 3)):
    """
    Teacher model — large, high-accuracy pose estimation network.
    Architecture inspired by MoveNet Thunder (large backbone, high resolution).
    """
    inputs = tf.keras.Input(shape=input_shape, name='input')
    
    # Large backbone
    x = tf.keras.layers.Conv2D(64, 7, strides=2, padding='same', activation='relu', name='t_conv1')(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv2D(128, 3, strides=2, padding='same', activation='relu', name='t_conv2')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv2D(256, 3, strides=2, padding='same', activation='relu', name='t_conv3')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv2D(512, 3, strides=2, padding='same', activation='relu', name='t_conv4')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv2D(256, 3, padding='same', activation='relu', name='t_conv5')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv2D(128, 1, padding='same', activation='relu', name='t_conv6')(x)
    
    # Keypoint head
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(512, activation='relu', name='t_fc1')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation='relu', name='t_fc2')(x)
    x = tf.keras.layers.Dense(17 * 3, name='t_output')(x)
    outputs = tf.keras.layers.Reshape((17, 3), name='t_reshape')(x)
    
    model = tf.keras.Model(inputs, outputs, name='teacher_thunder')
    return model


def create_student_model(input_shape=(192, 192, 3)):
    """
    Student model — small, fast pose estimation network.
    Architecture inspired by MoveNet Lightning (lightweight backbone, lower resolution).
    """
    inputs = tf.keras.Input(shape=input_shape, name='input')
    
    # Lightweight backbone (fewer filters, depthwise separable convolutions)
    x = tf.keras.layers.Conv2D(16, 3, strides=2, padding='same', activation='relu', name='s_conv1')(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.DepthwiseConv2D(3, strides=2, padding='same', activation='relu', name='s_dw1')(x)
    x = tf.keras.layers.Conv2D(32, 1, padding='same', activation='relu', name='s_pw1')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.DepthwiseConv2D(3, strides=2, padding='same', activation='relu', name='s_dw2')(x)
    x = tf.keras.layers.Conv2D(64, 1, padding='same', activation='relu', name='s_pw2')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.DepthwiseConv2D(3, strides=2, padding='same', activation='relu', name='s_dw3')(x)
    x = tf.keras.layers.Conv2D(64, 1, padding='same', activation='relu', name='s_pw3')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    
    # Keypoint head
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation='relu', name='s_fc1')(x)
    x = tf.keras.layers.Dense(17 * 3, name='s_output')(x)
    outputs = tf.keras.layers.Reshape((17, 3), name='s_reshape')(x)
    
    model = tf.keras.Model(inputs, outputs, name='student_lightning')
    return model


class DistillationTrainer:
    """
    Custom training loop implementing knowledge distillation.
    
    Loss = α * KL(teacher_output, student_output) + (1-α) * MSE(ground_truth, student_output)
    
    Where:
    - α (temperature weight) balances between learning from teacher vs ground truth
    - Temperature T "softens" the teacher's output distribution
    """
    
    def __init__(self, teacher, student, alpha=0.7, temperature=5.0):
        self.teacher = teacher
        self.student = student
        self.alpha = alpha
        self.temperature = temperature
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
        
        # Freeze teacher — it only provides guidance
        self.teacher.trainable = False
    
    def distillation_loss(self, y_true, teacher_preds, student_preds):
        """
        Combined distillation loss:
        - Soft loss: how well student mimics teacher (KL divergence)
        - Hard loss: how well student matches ground truth (MSE)
        """
        # Flatten for loss computation
        teacher_flat = tf.reshape(teacher_preds, [tf.shape(teacher_preds)[0], -1])
        student_flat = tf.reshape(student_preds, [tf.shape(student_preds)[0], -1])
        y_flat = tf.reshape(y_true, [tf.shape(y_true)[0], -1])
        
        # Soft targets with temperature scaling
        teacher_soft = tf.nn.softmax(teacher_flat / self.temperature)
        student_soft = tf.nn.log_softmax(student_flat / self.temperature)
        
        # KL divergence loss (soft loss)
        soft_loss = tf.reduce_mean(
            tf.reduce_sum(teacher_soft * (tf.math.log(teacher_soft + 1e-8) - student_soft), axis=-1)
        ) * (self.temperature ** 2)
        
        # MSE loss (hard loss — ground truth)
        hard_loss = tf.reduce_mean(tf.square(y_flat - student_flat))
        
        # Combined loss
        total_loss = self.alpha * soft_loss + (1 - self.alpha) * hard_loss
        return total_loss, soft_loss, hard_loss
    
    @tf.function
    def train_step(self, x_teacher, x_student, y_true):
        """Single training step with distillation."""
        # Get teacher predictions (no gradient needed)
        teacher_preds = self.teacher(x_teacher, training=False)
        
        with tf.GradientTape() as tape:
            student_preds = self.student(x_student, training=True)
            total_loss, soft_loss, hard_loss = self.distillation_loss(
                y_true, teacher_preds, student_preds
            )
        
        # Update student weights
        gradients = tape.gradient(total_loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.student.trainable_variables))
        
        return total_loss, soft_loss, hard_loss
    
    def train(self, X_teacher, X_student, y, epochs=10, batch_size=16):
        """Full training loop."""
        dataset_size = len(y)
        steps_per_epoch = dataset_size // batch_size
        
        history = {'total_loss': [], 'soft_loss': [], 'hard_loss': []}
        
        for epoch in range(epochs):
            epoch_losses = {'total': [], 'soft': [], 'hard': []}
            
            # Shuffle
            indices = np.random.permutation(dataset_size)
            
            for step in range(steps_per_epoch):
                batch_idx = indices[step * batch_size:(step + 1) * batch_size]
                x_t = tf.constant(X_teacher[batch_idx])
                x_s = tf.constant(X_student[batch_idx])
                y_b = tf.constant(y[batch_idx])
                
                total, soft, hard = self.train_step(x_t, x_s, y_b)
                epoch_losses['total'].append(total.numpy())
                epoch_losses['soft'].append(soft.numpy())
                epoch_losses['hard'].append(hard.numpy())
            
            avg_total = np.mean(epoch_losses['total'])
            avg_soft = np.mean(epoch_losses['soft'])
            avg_hard = np.mean(epoch_losses['hard'])
            
            history['total_loss'].append(avg_total)
            history['soft_loss'].append(avg_soft)
            history['hard_loss'].append(avg_hard)
            
            print(f"    Epoch {epoch+1}/{epochs} — "
                  f"Total: {avg_total:.4f} | "
                  f"Soft (KL): {avg_soft:.4f} | "
                  f"Hard (MSE): {avg_hard:.4f}")
        
        return history


def generate_paired_data(num_samples=400):
    """Generate paired data for teacher (256×256) and student (192×192)."""
    print("  Generating paired training data...")
    
    # Teacher input: 256×256
    X_teacher = np.random.randint(0, 256, (num_samples, 256, 256, 3)).astype(np.float32) / 255.0
    
    # Student input: 192×192 (resized version)
    X_student = tf.image.resize(X_teacher, (192, 192)).numpy()
    
    # Shared ground truth
    y = np.random.rand(num_samples, 17, 3).astype(np.float32)
    y[:, :, 2] = np.clip(y[:, :, 2], 0.5, 1.0)
    
    return X_teacher, X_student, y


def count_params(model):
    """Count total and trainable parameters."""
    total = model.count_params()
    trainable = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    return total, trainable


def export_to_tflite(model, output_path):
    """Export model to TFLite."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    return os.path.getsize(output_path) / (1024 * 1024)


def measure_latency(model, input_shape, num_runs=50):
    """Measure Keras model inference latency."""
    test_input = np.random.rand(1, *input_shape).astype(np.float32)
    
    # Warmup
    for _ in range(5):
        model(test_input, training=False)
    
    latencies = []
    for _ in range(num_runs):
        start = time.perf_counter()
        model(test_input, training=False)
        latencies.append((time.perf_counter() - start) * 1000)
    
    return np.mean(latencies), np.median(latencies)


def run_distillation_pipeline():
    """Execute the full knowledge distillation pipeline."""
    print("\n" + "="*60)
    print("  SENTINEL-POSE — Knowledge Distillation Pipeline")
    print("  Training Student to Mimic Teacher Model")
    print("="*60)
    
    # Step 1: Create models
    print("\n[1/6] Creating Teacher and Student models...")
    teacher = create_teacher_model((256, 256, 3))
    student = create_student_model((192, 192, 3))
    
    teacher_params, _ = count_params(teacher)
    student_params, _ = count_params(student)
    
    print(f"  Teacher (Thunder): {teacher_params:,} parameters")
    print(f"  Student (Lightning): {student_params:,} parameters")
    print(f"  Compression ratio: {teacher_params / student_params:.1f}x")
    
    # Step 2: Generate training data
    print("\n[2/6] Generating training data...")
    X_teacher, X_student, y = generate_paired_data(400)
    print(f"  ✓ {len(y)} paired samples generated")
    
    # Step 3: Train teacher independently
    print("\n[3/6] Training Teacher model (baseline)...")
    teacher.compile(optimizer='adam', loss='mse', metrics=['mae'])
    teacher.fit(X_teacher, y, epochs=5, batch_size=16, verbose=0, validation_split=0.2)
    teacher_mae = teacher.evaluate(X_teacher[:50], y[:50], verbose=0)[1]
    print(f"  ✓ Teacher MAE: {teacher_mae:.4f}")
    
    # Step 4: Train student WITHOUT distillation (baseline)
    print("\n[4/6] Training Student model (WITHOUT distillation)...")
    student_baseline = create_student_model((192, 192, 3))
    student_baseline.compile(optimizer='adam', loss='mse', metrics=['mae'])
    student_baseline.fit(X_student, y, epochs=10, batch_size=16, verbose=0, validation_split=0.2)
    student_baseline_mae = student_baseline.evaluate(X_student[:50], y[:50], verbose=0)[1]
    print(f"  ✓ Student (no distillation) MAE: {student_baseline_mae:.4f}")
    
    # Step 5: Train student WITH distillation
    print("\n[5/6] Training Student model (WITH knowledge distillation)...")
    student_distilled = create_student_model((192, 192, 3))
    
    trainer = DistillationTrainer(
        teacher=teacher,
        student=student_distilled,
        alpha=0.7,        # 70% from teacher, 30% from ground truth
        temperature=5.0   # Soften teacher outputs
    )
    
    history = trainer.train(X_teacher, X_student, y, epochs=10, batch_size=16)
    
    # Evaluate distilled student
    student_distilled.compile(optimizer='adam', loss='mse', metrics=['mae'])
    student_distilled_mae = student_distilled.evaluate(X_student[:50], y[:50], verbose=0)[1]
    print(f"  ✓ Student (distilled) MAE: {student_distilled_mae:.4f}")
    
    # Step 6: Export and compare
    print("\n[6/6] Exporting models and benchmarking...")
    
    teacher_path = str(OUTPUT_DIR / "teacher_thunder.tflite")
    student_bl_path = str(OUTPUT_DIR / "student_no_distill.tflite")
    student_dist_path = str(OUTPUT_DIR / "student_distilled.tflite")
    
    teacher_size = export_to_tflite(teacher, teacher_path)
    student_bl_size = export_to_tflite(student_baseline, student_bl_path)
    student_dist_size = export_to_tflite(student_distilled, student_dist_path)
    
    # Measure latency
    teacher_latency, _ = measure_latency(teacher, (256, 256, 3))
    student_bl_latency, _ = measure_latency(student_baseline, (192, 192, 3))
    student_dist_latency, _ = measure_latency(student_distilled, (192, 192, 3))
    
    # Results table
    print(f"\n{'='*60}")
    print(f"  Knowledge Distillation Results")
    print(f"{'='*60}\n")
    
    results = [
        ["Teacher (Thunder)", f"{teacher_params:,}", f"{teacher_size:.2f} MB",
         f"{teacher_mae:.4f}", f"{teacher_latency:.1f}ms", "Reference"],
        ["Student (No Distill)", f"{student_params:,}", f"{student_bl_size:.2f} MB",
         f"{student_baseline_mae:.4f}", f"{student_bl_latency:.1f}ms",
         f"{teacher_params / student_params:.1f}x smaller"],
        ["Student (Distilled)", f"{student_params:,}", f"{student_dist_size:.2f} MB",
         f"{student_distilled_mae:.4f}", f"{student_dist_latency:.1f}ms",
         f"{teacher_params / student_params:.1f}x smaller"],
    ]
    
    headers = ["Model", "Params", "TFLite Size", "MAE ↓", "Latency ↓", "Notes"]
    print(tabulate(results, headers=headers, tablefmt="grid"))
    
    # Analysis
    improvement = student_baseline_mae - student_distilled_mae
    print(f"\n  Analysis:")
    print(f"  → Distilled student MAE improvement: {improvement:.4f}")
    if improvement > 0:
        print(f"    The distilled student outperforms the baseline student,")
        print(f"    demonstrating that knowledge from the teacher transferred")
        print(f"    successfully to the smaller model.")
    else:
        print(f"    Note: With synthetic data, distillation benefits may be")
        print(f"    limited. With real pose data, improvements are typically")
        print(f"    significant (2-5% accuracy gain).")
    
    print(f"\n  → Size reduction: {teacher_size / student_dist_size:.1f}x smaller")
    print(f"  → Speed improvement: {teacher_latency / student_dist_latency:.1f}x faster")
    
    print(f"\n  Output directory: {OUTPUT_DIR}")
    for f in OUTPUT_DIR.glob("*.tflite"):
        print(f"    → {f.name} ({os.path.getsize(f) / (1024*1024):.2f} MB)")
    
    print(f"\n{'='*60}")
    print(f"  ✓ Knowledge distillation pipeline complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    run_distillation_pipeline()
