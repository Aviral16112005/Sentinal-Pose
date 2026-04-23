"""
Sentinel-Pose — Model Quantization Pipeline
============================================
Demonstrates three quantization strategies for edge deployment:
1. Dynamic Range Quantization (no calibration data needed)
2. Full Integer Quantization (INT8) with representative dataset
3. Float16 Quantization (GPU-optimized)

Converts MoveNet from FP32 to optimized TFLite formats and benchmarks results.
"""

import os
import sys
import time
import numpy as np
import tensorflow as tf
from pathlib import Path
from tabulate import tabulate

# Output directory
OUTPUT_DIR = Path(__file__).parent / "optimized_models"
OUTPUT_DIR.mkdir(exist_ok=True)


def download_movenet_model(model_name="movenet_thunder"):
    """Download MoveNet SavedModel from TensorFlow Hub."""
    print(f"\n{'='*60}")
    print(f"  Downloading MoveNet {model_name.split('_')[1].title()}")
    print(f"{'='*60}")
    
    model_url = {
        "movenet_lightning": "https://tfhub.dev/google/movenet/singlepose/lightning/4",
        "movenet_thunder": "https://tfhub.dev/google/movenet/singlepose/thunder/4",
    }
    
    url = model_url.get(model_name)
    if not url:
        raise ValueError(f"Unknown model: {model_name}")
    
    import tensorflow_hub as hub
    print(f"  Loading from TF Hub: {url}")
    model = hub.load(url)
    
    # Get the concrete function for serving
    concrete_func = model.signatures['serving_default']
    print(f"  ✓ Model loaded successfully")
    print(f"  Input shape: {concrete_func.structured_input_signature}")
    
    return model, concrete_func


def get_concrete_function(model_name="movenet_thunder"):
    """Get a concrete function suitable for TFLite conversion."""
    print(f"\n  Preparing model for conversion...")
    
    # Input shape depends on model variant
    if "lightning" in model_name:
        input_shape = [1, 192, 192, 3]
    else:  # thunder
        input_shape = [1, 256, 256, 3]
    
    import tensorflow_hub as hub
    model_url = {
        "movenet_lightning": "https://tfhub.dev/google/movenet/singlepose/lightning/4",
        "movenet_thunder": "https://tfhub.dev/google/movenet/singlepose/thunder/4",
    }
    
    url = model_url.get(model_name)
    model = hub.load(url)
    concrete_func = model.signatures['serving_default']
    
    return concrete_func, input_shape


def representative_dataset_gen(input_shape, num_samples=100):
    """
    Generate representative dataset for full integer quantization.
    Uses random images as calibration data for demonstration.
    In production, use actual pose images for better accuracy.
    """
    def _generator():
        for _ in range(num_samples):
            # Generate random image data normalized to [0, 255] int32
            data = np.random.randint(0, 256, size=input_shape).astype(np.int32)
            yield [data]
    return _generator


def quantize_dynamic_range(saved_model_path, output_path):
    """
    Strategy 1: Dynamic Range Quantization
    - Quantizes weights from FP32 to INT8 at conversion time
    - Activations remain in floating point during inference
    - No calibration data needed
    - ~4x model size reduction
    """
    print(f"\n{'='*60}")
    print(f"  Strategy 1: Dynamic Range Quantization")
    print(f"{'='*60}")
    
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    print("  Converting...")
    start = time.time()
    tflite_model = converter.convert()
    elapsed = time.time() - start
    
    # Save
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  ✓ Saved to: {output_path}")
    print(f"  ✓ Size: {size_mb:.2f} MB")
    print(f"  ✓ Conversion time: {elapsed:.2f}s")
    
    return size_mb


def quantize_full_integer(saved_model_path, output_path, input_shape):
    """
    Strategy 2: Full Integer Quantization (INT8)
    - Both weights AND activations quantized to INT8
    - Requires representative dataset for calibration
    - Best for CPU/NPU/Edge TPU deployment
    - ~4x model size reduction + significant latency improvement
    """
    print(f"\n{'='*60}")
    print(f"  Strategy 2: Full Integer Quantization (INT8)")
    print(f"{'='*60}")
    
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Configure for full integer quantization
    converter.representative_dataset = representative_dataset_gen(input_shape)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    print("  Converting with calibration data (100 samples)...")
    start = time.time()
    
    try:
        tflite_model = converter.convert()
        elapsed = time.time() - start
        
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"  ✓ Saved to: {output_path}")
        print(f"  ✓ Size: {size_mb:.2f} MB")
        print(f"  ✓ Conversion time: {elapsed:.2f}s")
        return size_mb
    except Exception as e:
        print(f"  ⚠ Full INT8 quantization failed: {e}")
        print(f"  → Falling back to INT8 weights + INT8 activations with float fallback")
        
        converter2 = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)
        converter2.optimizations = [tf.lite.Optimize.DEFAULT]
        converter2.representative_dataset = representative_dataset_gen(input_shape)
        converter2.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
            tf.lite.OpsSet.TFLITE_BUILTINS
        ]
        
        tflite_model = converter2.convert()
        elapsed = time.time() - start
        
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"  ✓ Saved (with float fallback): {output_path}")
        print(f"  ✓ Size: {size_mb:.2f} MB")
        return size_mb


def quantize_float16(saved_model_path, output_path):
    """
    Strategy 3: Float16 Quantization
    - Converts weights from FP32 to FP16
    - ~2x model size reduction
    - Good for GPU-accelerated inference
    - Minimal accuracy impact
    """
    print(f"\n{'='*60}")
    print(f"  Strategy 3: Float16 Quantization")
    print(f"{'='*60}")
    
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    
    print("  Converting...")
    start = time.time()
    tflite_model = converter.convert()
    elapsed = time.time() - start
    
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  ✓ Saved to: {output_path}")
    print(f"  ✓ Size: {size_mb:.2f} MB")
    print(f"  ✓ Conversion time: {elapsed:.2f}s")
    
    return size_mb


def get_baseline_size(saved_model_path):
    """Calculate size of original SavedModel directory."""
    total = 0
    for dirpath, dirnames, filenames in os.walk(saved_model_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            total += os.path.getsize(fp)
    return total / (1024 * 1024)


def measure_inference_latency(tflite_path, input_shape, num_runs=50):
    """Measure average inference latency for a TFLite model."""
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Prepare input
    input_dtype = input_details[0]['dtype']
    if input_dtype == np.int8:
        test_input = np.random.randint(-128, 127, size=input_shape).astype(np.int8)
    elif input_dtype == np.float16:
        test_input = np.random.randn(*input_shape).astype(np.float16)
    else:
        test_input = np.random.randint(0, 256, size=input_shape).astype(np.int32)
    
    # Warmup
    for _ in range(5):
        interpreter.set_tensor(input_details[0]['index'], test_input)
        interpreter.invoke()
    
    # Benchmark
    latencies = []
    for _ in range(num_runs):
        start = time.perf_counter()
        interpreter.set_tensor(input_details[0]['index'], test_input)
        interpreter.invoke()
        latencies.append((time.perf_counter() - start) * 1000)
    
    return {
        'mean': np.mean(latencies),
        'median': np.median(latencies),
        'p95': np.percentile(latencies, 95),
        'min': np.min(latencies),
    }


def run_quantization_pipeline():
    """Execute the full quantization pipeline."""
    print("\n" + "="*60)
    print("  SENTINEL-POSE — Model Quantization Pipeline")
    print("  Edge AI Model Optimization for Mobile Deployment")
    print("="*60)
    
    model_name = "movenet_thunder"
    
    # Determine input shape
    if "lightning" in model_name:
        input_shape = [1, 192, 192, 3]
    else:
        input_shape = [1, 256, 256, 3]
    
    # Step 1: Download and save model
    print("\n[1/5] Downloading baseline model...")
    try:
        import tensorflow_hub as hub
        model_url = "https://tfhub.dev/google/movenet/singlepose/thunder/4"
        model = hub.load(model_url)
        
        saved_model_path = str(OUTPUT_DIR / "movenet_thunder_saved_model")
        tf.saved_model.save(model, saved_model_path)
        baseline_size = get_baseline_size(saved_model_path)
        print(f"  ✓ Baseline model size: {baseline_size:.2f} MB")
    except ImportError:
        print("  ⚠ tensorflow_hub not installed. Install with: pip install tensorflow-hub")
        print("  → Running in demo mode with a simple test model...")
        
        # Create a simple demo model for testing the pipeline
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=input_shape[1:]),
            tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
            tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(17 * 3),  # 17 keypoints * (x, y, confidence)
            tf.keras.layers.Reshape((17, 3))
        ])
        
        saved_model_path = str(OUTPUT_DIR / "demo_pose_model")
        tf.saved_model.save(model, saved_model_path)
        baseline_size = get_baseline_size(saved_model_path)
        print(f"  ✓ Demo model size: {baseline_size:.2f} MB")
    
    results = [["FP32 Baseline", f"{baseline_size:.2f} MB", "1.0x", "-", "-"]]
    
    # Step 2: Dynamic Range Quantization
    print("\n[2/5] Applying Dynamic Range Quantization...")
    dr_path = str(OUTPUT_DIR / "movenet_dynamic_range.tflite")
    dr_size = quantize_dynamic_range(saved_model_path, dr_path)
    dr_reduction = baseline_size / dr_size if dr_size > 0 else 0
    dr_latency = measure_inference_latency(dr_path, input_shape)
    results.append([
        "Dynamic Range (INT8 weights)",
        f"{dr_size:.2f} MB",
        f"{dr_reduction:.1f}x",
        f"{dr_latency['mean']:.1f}ms",
        f"{dr_latency['p95']:.1f}ms"
    ])
    
    # Step 3: Full Integer Quantization
    print("\n[3/5] Applying Full Integer Quantization (INT8)...")
    int8_path = str(OUTPUT_DIR / "movenet_full_int8.tflite")
    int8_size = quantize_full_integer(saved_model_path, int8_path, input_shape)
    int8_reduction = baseline_size / int8_size if int8_size > 0 else 0
    int8_latency = measure_inference_latency(int8_path, input_shape)
    results.append([
        "Full INT8 (weights + activations)",
        f"{int8_size:.2f} MB",
        f"{int8_reduction:.1f}x",
        f"{int8_latency['mean']:.1f}ms",
        f"{int8_latency['p95']:.1f}ms"
    ])
    
    # Step 4: Float16 Quantization
    print("\n[4/5] Applying Float16 Quantization...")
    fp16_path = str(OUTPUT_DIR / "movenet_float16.tflite")
    fp16_size = quantize_float16(saved_model_path, fp16_path)
    fp16_reduction = baseline_size / fp16_size if fp16_size > 0 else 0
    fp16_latency = measure_inference_latency(fp16_path, input_shape)
    results.append([
        "Float16 (GPU optimized)",
        f"{fp16_size:.2f} MB",
        f"{fp16_reduction:.1f}x",
        f"{fp16_latency['mean']:.1f}ms",
        f"{fp16_latency['p95']:.1f}ms"
    ])
    
    # Step 5: Print comparison
    print(f"\n{'='*60}")
    print(f"  Quantization Results Summary")
    print(f"{'='*60}\n")
    
    headers = ["Strategy", "Model Size", "Size Reduction", "Avg Latency", "P95 Latency"]
    print(tabulate(results, headers=headers, tablefmt="grid"))
    
    print(f"\n  Output directory: {OUTPUT_DIR}")
    print(f"  Files generated:")
    for f in OUTPUT_DIR.glob("*.tflite"):
        print(f"    → {f.name} ({os.path.getsize(f) / (1024*1024):.2f} MB)")
    
    print(f"\n{'='*60}")
    print(f"  ✓ Quantization pipeline complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    run_quantization_pipeline()
