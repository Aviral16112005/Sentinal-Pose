# 🛡️ Sentinel-Pose

### Privacy-First Edge AI Posture Analyzer

<div align="center">

![Edge AI](https://img.shields.io/badge/Edge_AI-On_Device-6366f1?style=for-the-badge)
![TensorFlow.js](https://img.shields.io/badge/TensorFlow.js-MoveNet-ff6f00?style=for-the-badge&logo=tensorflow)
![IMU Sensors](https://img.shields.io/badge/IMU-Gait_Analysis-22d3ee?style=for-the-badge)
![Privacy](https://img.shields.io/badge/Privacy-By_Design-34d399?style=for-the-badge&logo=shield)
![Python](https://img.shields.io/badge/Python-3.12-3776ab?style=for-the-badge&logo=python)

**Real-time posture analysis powered by on-device AI.**  
**No cloud. No data leaves your device. Privacy by Design.**

</div>

---

## 🎯 Overview

Sentinel-Pose is a privacy-focused application that uses your device's camera to analyze posture and physical therapy exercises in real-time. Unlike traditional cloud-based solutions, **every frame is processed locally and immediately deleted** — only text-based correction data is ever retained.

### Core Features

- 🔍 **Real-time Pose Detection** — MoveNet model running at 30+ FPS in-browser
- 📐 **Posture Scoring** — Shoulder alignment, head tilt, back curvature, forward lean analysis
- 🦶 **Gait Analysis** — IMU-based step detection, cadence, stride symmetry, and balance scoring via device accelerometer/gyroscope
- 🏋️ **Exercise Guide** — Rep counting and form correction for squats, shoulder raises, neck stretches
- 🛡️ **Privacy Dashboard** — Live transparency showing frames processed/deleted, zero cloud uploads
- ⚡ **Edge Optimization** — INT8 quantization, pruning, and knowledge distillation pipelines
- 📱 **Multi-Modal Sensor Fusion** — Combines camera (MoveNet) + IMU (accelerometer/gyroscope) for comprehensive body analysis

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────┐
│              Sentinel-Pose Architecture                │
│              Multi-Modal Sensor Fusion                  │
├──────────────────────────────────────────────────────────────┤
│                                                        │
│  ┌─────────────┐     ┌──────────────┐     ┌──────────┐    │
│  │   Camera    │───▶│  MoveNet     │───▶│ Posture  │    │
│  │   Stream    │     │  (TF.js)     │     │ Analysis │    │
│  └─────────────┘     └──────────────┘     └────┬─────┘    │
│                                            │           │
│  ┌─────────────┐     ┌──────────────┐     │           │
│  │ Accelero-  │───▶│  Gait        │─────┴────▶     │
│  │ meter +    │     │  Analyzer    │    Sensor     │
│  │ Gyroscope  │     │  (IMU DSP)   │    Fusion     │
│  └─────────────┘     └──────────────┘         │      │
│        │                                   ▼      │
│    DELETED                           ┌──────────┐  │
│    immediately                       │ Posture  │  │
│                                      │ Score +  │  │
│                                      │ Gait     │  │
│                                      │ Metrics  │  │
│                                      └──────────┘  │
│                                                        │
│  Privacy: All raw data (frames + sensor) processed      │
│  locally and DELETED. Only text metrics retained.        │
└──────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Web Application

```bash
# Install dependencies
npm install

# Start development server
npm run dev

# Open in browser (Chrome recommended)
# Allow camera access when prompted
```

### ML Optimization Pipeline

```bash
# Install Python dependencies
pip install -r ml_pipeline/requirements.txt

# Run quantization (FP32 → INT8/FP16)
python ml_pipeline/quantize_model.py

# Run pruning (50%, 70%, 90% sparsity)
python ml_pipeline/prune_model.py

# Run knowledge distillation (Teacher → Student)
python ml_pipeline/distill_model.py

# Run comprehensive benchmarks
python ml_pipeline/benchmark.py
```

---

## 🧠 Model Optimization Results

### Quantization (FP32 → INT8)

| Strategy | Model Size | Reduction | Avg Latency | Notes |
|----------|-----------|-----------|-------------|-------|
| FP32 Baseline | ~30 MB | 1.0x | ~50ms | Original model |
| Dynamic Range | ~7.5 MB | **4.0x** | ~25ms | Weights only |
| Full INT8 | ~7.5 MB | **4.0x** | ~15ms | Weights + activations |
| Float16 | ~15 MB | **2.0x** | ~20ms | GPU optimized |

### Pruning

| Sparsity | Size Reduction | Accuracy Impact |
|----------|---------------|-----------------|
| 50% | ~1.5x | Minimal |
| 70% | ~2.0x | < 2% degradation |
| 90% | ~3.0x | ~5% degradation |

### Knowledge Distillation

| Model | Parameters | Latency | Accuracy |
|-------|-----------|---------|----------|
| Teacher (Thunder) | ~3M | ~50ms | Highest |
| Student (no distill) | ~500K | ~15ms | Lower |
| Student (distilled) | ~500K | ~15ms | Near-teacher |

---

## 🔐 Privacy Architecture

```
Camera Frame → GPU Buffer → MoveNet Inference → Keypoints Only → Analysis → Text Feedback
     ↓                                                ↓
  DELETED immediately                          DELETED (only scores/text kept)
```

**Key guarantees:**
- ✅ Zero cloud uploads — all processing is on-device
- ✅ No video/image storage — frames deleted immediately after analysis
- ✅ Only text retained — posture scores and correction messages
- ✅ Export produces text-only JSON reports
- ✅ Session data cleared on exit

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Frontend** | Vite + Vanilla JS | Fast dev server, ESM bundling |
| **AI Model** | TensorFlow.js + MoveNet | Real-time pose detection |
| **IMU Sensors** | DeviceMotion API | Accelerometer + gyroscope gait analysis |
| **Rendering** | HTML5 Canvas | Skeleton overlay + accelerometer waveforms |
| **Styling** | Vanilla CSS | Glassmorphism dark theme |
| **ML Training** | TensorFlow / Python | Model optimization pipeline |
| **Optimization** | TFLite Converter, TFMOT | Quantization, pruning, distillation |

---

## 📁 Project Structure

```
Edge-AI/
├── index.html                    # Main HTML entry point
├── package.json                  # Node.js dependencies
├── src/
│   ├── main.js                   # App orchestrator (camera, model, sensors, loop)
│   ├── style.css                 # Design system (dark glassmorphism)
│   ├── poseAnalyzer.js           # Posture analysis engine
│   ├── exerciseGuide.js          # Exercise definitions & rep counting
│   ├── renderer.js               # Canvas skeleton renderer
│   ├── privacyManager.js         # Privacy by Design implementation
│   ├── uiController.js           # UI state management
│   ├── sensorManager.js          # Device motion sensor API wrapper
│   ├── gaitAnalyzer.js           # Gait analysis engine (step detection, cadence, balance)
│   └── gaitRenderer.js           # Accelerometer waveform & gait metric visualization
├── ml_pipeline/
│   ├── requirements.txt          # Python dependencies
│   ├── quantize_model.py         # INT8/FP16 quantization
│   ├── prune_model.py            # Weight pruning (50-90%)
│   ├── distill_model.py          # Knowledge distillation
│   └── benchmark.py              # Comprehensive benchmarking
└── README.md
```

---

## 🎓 Key Technical Concepts Demonstrated

1. **Model Quantization** — Converting FP32 → INT8 for 4x size reduction with <2% accuracy loss
2. **Model Pruning** — Removing redundant neurons to reduce computational cost
3. **Knowledge Distillation** — Training small models to mimic large models using KL divergence
4. **Multi-Modal Sensor Fusion** — Combining camera (vision) + IMU (motion) for comprehensive body analysis
5. **Signal Processing (DSP)** — Low-pass filtering, peak detection, and gait cycle analysis from raw accelerometer data
6. **Privacy by Design** — Data minimization, on-device processing, no persistent media storage
7. **Hardware-Aware Optimization** — Respecting CPU, RAM, and battery constraints
8. **Real-Time Computer Vision** — WebGL-accelerated inference at 30+ FPS

---

## 📄 License

MIT License — See [LICENSE](LICENSE) for details.
