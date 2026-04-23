"""
Sentinel-Pose — Comprehensive Model Benchmarking Suite
======================================================
Benchmarks all optimized models across key metrics:
- Model size (disk footprint)
- Inference latency (CPU)
- Memory usage estimation
- Generates comparison charts

Produces visual and tabular reports suitable for portfolio documentation.
"""

import os
import time
import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from tabulate import tabulate

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("⚠ matplotlib not installed. Charts will be skipped.")

OUTPUT_DIR = Path(__file__).parent
CHART_DIR = OUTPUT_DIR / "benchmark_charts"
CHART_DIR.mkdir(exist_ok=True)


def find_all_tflite_models():
    """Discover all TFLite models in the pipeline output directories."""
    models = []
    search_dirs = [
        OUTPUT_DIR / "optimized_models",
        OUTPUT_DIR / "pruned_models",
        OUTPUT_DIR / "distilled_models",
    ]
    
    for dir_path in search_dirs:
        if dir_path.exists():
            for f in dir_path.glob("*.tflite"):
                models.append({
                    'name': f.stem,
                    'path': str(f),
                    'category': dir_path.name,
                    'size_mb': os.path.getsize(f) / (1024 * 1024),
                })
    
    return models


def benchmark_latency(model_path, num_runs=100, warmup=10):
    """Measure inference latency for a TFLite model."""
    try:
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Prepare input
        input_shape = input_details[0]['shape']
        input_dtype = input_details[0]['dtype']
        
        if input_dtype == np.int8:
            test_input = np.random.randint(-128, 127, size=input_shape).astype(np.int8)
        elif input_dtype == np.uint8:
            test_input = np.random.randint(0, 255, size=input_shape).astype(np.uint8)
        elif input_dtype == np.float16:
            test_input = np.random.randn(*input_shape).astype(np.float16)
        else:
            test_input = np.random.randint(0, 256, size=input_shape).astype(input_dtype)
        
        # Warmup
        for _ in range(warmup):
            interpreter.set_tensor(input_details[0]['index'], test_input)
            interpreter.invoke()
        
        # Benchmark
        latencies = []
        for _ in range(num_runs):
            start = time.perf_counter()
            interpreter.set_tensor(input_details[0]['index'], test_input)
            interpreter.invoke()
            elapsed = (time.perf_counter() - start) * 1000
            latencies.append(elapsed)
        
        return {
            'mean_ms': np.mean(latencies),
            'median_ms': np.median(latencies),
            'p95_ms': np.percentile(latencies, 95),
            'p99_ms': np.percentile(latencies, 99),
            'min_ms': np.min(latencies),
            'max_ms': np.max(latencies),
            'std_ms': np.std(latencies),
            'fps': 1000 / np.mean(latencies),
            'input_shape': list(input_shape),
            'input_dtype': str(input_dtype),
        }
    except Exception as e:
        return {'error': str(e)}


def estimate_memory(model_path):
    """Estimate runtime memory usage of a TFLite model."""
    try:
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        
        # Sum up tensor sizes
        total_bytes = 0
        for detail in interpreter.get_tensor_details():
            shape = detail['shape']
            dtype = detail['dtype']
            element_size = np.dtype(dtype).itemsize
            total_bytes += np.prod(shape) * element_size
        
        return total_bytes / (1024 * 1024)  # MB
    except Exception as e:
        return 0


def generate_size_chart(models, output_path):
    """Generate model size comparison bar chart."""
    if not HAS_MATPLOTLIB:
        return
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    names = [m['name'].replace('_', '\n') for m in models]
    sizes = [m['size_mb'] for m in models]
    categories = [m['category'] for m in models]
    
    # Color by category
    color_map = {
        'optimized_models': '#6366f1',
        'pruned_models': '#22d3ee',
        'distilled_models': '#34d399',
    }
    colors = [color_map.get(c, '#94a3b8') for c in categories]
    
    bars = ax.barh(names, sizes, color=colors, edgecolor='white', linewidth=0.5)
    
    # Add size labels
    for bar, size in zip(bars, sizes):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                f'{size:.2f} MB', va='center', fontsize=9, color='#333')
    
    ax.set_xlabel('Model Size (MB)', fontsize=11)
    ax.set_title('Sentinel-Pose — Model Size Comparison', fontsize=14, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.invert_yaxis()
    
    # Legend
    from matplotlib.patches import Patch
    legend_items = [
        Patch(facecolor='#6366f1', label='Quantized'),
        Patch(facecolor='#22d3ee', label='Pruned'),
        Patch(facecolor='#34d399', label='Distilled'),
    ]
    ax.legend(handles=legend_items, loc='lower right', framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Size chart saved: {output_path}")


def generate_latency_chart(results, output_path):
    """Generate latency comparison chart."""
    if not HAS_MATPLOTLIB:
        return
    
    valid = [(r['name'], r['latency']) for r in results if 'error' not in r.get('latency', {})]
    if not valid:
        return
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    names = [v[0].replace('_', '\n') for v in valid]
    means = [v[1]['mean_ms'] for v in valid]
    p95s = [v[1]['p95_ms'] for v in valid]
    
    x = np.arange(len(names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, means, width, label='Mean', color='#6366f1', alpha=0.85)
    bars2 = ax.bar(x + width/2, p95s, width, label='P95', color='#f43f5e', alpha=0.85)
    
    ax.set_ylabel('Latency (ms)', fontsize=11)
    ax.set_title('Sentinel-Pose — Inference Latency Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Add value labels
    for bar in bars1:
        ax.annotate(f'{bar.get_height():.1f}',
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Latency chart saved: {output_path}")


def generate_combined_chart(results, output_path):
    """Generate combined size vs latency scatter plot."""
    if not HAS_MATPLOTLIB:
        return
    
    valid = [(r['name'], r['size_mb'], r['latency']['mean_ms'], r['category'])
             for r in results if 'error' not in r.get('latency', {})]
    if not valid:
        return
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    color_map = {
        'optimized_models': '#6366f1',
        'pruned_models': '#22d3ee',
        'distilled_models': '#34d399',
    }
    
    for name, size, latency, cat in valid:
        color = color_map.get(cat, '#94a3b8')
        ax.scatter(size, latency, s=150, c=color, edgecolors='white',
                   linewidth=1.5, zorder=5, alpha=0.9)
        ax.annotate(name.replace('_', ' '), (size, latency),
                    xytext=(8, 8), textcoords='offset points',
                    fontsize=7, color='#555')
    
    ax.set_xlabel('Model Size (MB)', fontsize=11)
    ax.set_ylabel('Inference Latency (ms)', fontsize=11)
    ax.set_title('Sentinel-Pose — Size vs Latency Tradeoff', fontsize=14, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.2)
    
    # Ideal region annotation
    ax.annotate('← Ideal\n(small, fast)', xy=(0.05, 0.05),
                xycoords='axes fraction', fontsize=10, color='#34d399',
                fontweight='bold', alpha=0.7)
    
    from matplotlib.patches import Patch
    legend_items = [
        Patch(facecolor='#6366f1', label='Quantized'),
        Patch(facecolor='#22d3ee', label='Pruned'),
        Patch(facecolor='#34d399', label='Distilled'),
    ]
    ax.legend(handles=legend_items, loc='upper right')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Combined chart saved: {output_path}")


def run_benchmark():
    """Execute comprehensive benchmarking suite."""
    print("\n" + "="*60)
    print("  SENTINEL-POSE — Model Benchmark Suite")
    print("  Comprehensive Performance Analysis")
    print("="*60)
    
    # Discover models
    print("\n[1/4] Discovering optimized models...")
    models = find_all_tflite_models()
    
    if not models:
        print("  ⚠ No TFLite models found. Run the optimization pipelines first:")
        print("    python quantize_model.py")
        print("    python prune_model.py")
        print("    python distill_model.py")
        return
    
    print(f"  Found {len(models)} models:")
    for m in models:
        print(f"    → {m['name']} ({m['category']}) — {m['size_mb']:.2f} MB")
    
    # Benchmark each model
    print(f"\n[2/4] Benchmarking inference latency ({len(models)} models)...")
    results = []
    
    for i, m in enumerate(models):
        print(f"\n  [{i+1}/{len(models)}] {m['name']}...")
        latency = benchmark_latency(m['path'])
        memory = estimate_memory(m['path'])
        
        result = {
            **m,
            'latency': latency,
            'memory_mb': memory,
        }
        results.append(result)
        
        if 'error' not in latency:
            print(f"    Mean: {latency['mean_ms']:.2f}ms | "
                  f"P95: {latency['p95_ms']:.2f}ms | "
                  f"FPS: {latency['fps']:.0f} | "
                  f"Memory: {memory:.1f} MB")
        else:
            print(f"    ⚠ Error: {latency['error']}")
    
    # Generate charts
    print(f"\n[3/4] Generating benchmark charts...")
    generate_size_chart(models, str(CHART_DIR / "model_size_comparison.png"))
    generate_latency_chart(results, str(CHART_DIR / "latency_comparison.png"))
    generate_combined_chart(results, str(CHART_DIR / "size_vs_latency.png"))
    
    # Print summary table
    print(f"\n[4/4] Results Summary")
    print(f"{'='*60}\n")
    
    table_data = []
    for r in results:
        if 'error' in r.get('latency', {}):
            table_data.append([
                r['name'], r['category'], f"{r['size_mb']:.2f} MB",
                "Error", "-", "-", f"{r['memory_mb']:.1f} MB"
            ])
        else:
            table_data.append([
                r['name'], r['category'], f"{r['size_mb']:.2f} MB",
                f"{r['latency']['mean_ms']:.1f}ms",
                f"{r['latency']['p95_ms']:.1f}ms",
                f"{r['latency']['fps']:.0f}",
                f"{r['memory_mb']:.1f} MB"
            ])
    
    headers = ["Model", "Category", "Size", "Avg Latency", "P95 Latency", "FPS", "Memory"]
    print(tabulate(table_data, headers=headers, tablefmt="grid"))
    
    # Save results as JSON
    json_path = CHART_DIR / "benchmark_results.json"
    with open(json_path, 'w') as f:
        # Convert numpy types for JSON serialization
        clean_results = []
        for r in results:
            clean = {k: v for k, v in r.items() if k != 'latency'}
            if 'latency' in r and 'error' not in r['latency']:
                clean['latency'] = {k: float(v) if isinstance(v, (np.floating, float)) else v
                                    for k, v in r['latency'].items()}
            clean['memory_mb'] = float(r.get('memory_mb', 0))
            clean['size_mb'] = float(r['size_mb'])
            clean_results.append(clean)
        json.dump(clean_results, f, indent=2, default=str)
    
    print(f"\n  Results saved to: {json_path}")
    print(f"  Charts saved to: {CHART_DIR}")
    
    print(f"\n{'='*60}")
    print(f"  ✓ Benchmark suite complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    run_benchmark()
