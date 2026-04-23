/**
 * Sentinel-Pose — Main Entry Point
 * Orchestrates camera, model loading, inference loop, and all modules.
 * TensorFlow.js and pose-detection are loaded via CDN (global scope).
 */

import { PoseAnalyzer } from './poseAnalyzer.js';
import { ExerciseGuide } from './exerciseGuide.js';
import { Renderer } from './renderer.js';
import { PrivacyManager } from './privacyManager.js';
import { UIController } from './uiController.js';
import { SensorManager } from './sensorManager.js';
import { GaitAnalyzer } from './gaitAnalyzer.js';
import { GaitRenderer } from './gaitRenderer.js';

import './style.css';

// Global references from CDN scripts
const tfReady = () => typeof tf !== 'undefined';
const pdReady = () => typeof poseDetection !== 'undefined';

// ===== Application State =====
const state = {
  detector: null,
  video: null,
  canvas: null,
  stream: null,
  isRunning: false,
  animationId: null,
  facingMode: 'user',
  modelType: 'lightning', // 'lightning' or 'thunder'
  
  // Performance tracking
  fps: 0,
  frameCount: 0,
  lastFpsTime: 0,
  lastInferenceTime: 0,
};

// ===== Module Instances =====
const analyzer = new PoseAnalyzer();
const exerciseGuide = new ExerciseGuide();
let renderer = null;
const privacy = new PrivacyManager();
const ui = new UIController();

// Gait analysis modules
const sensorManager = new SensorManager();
const gaitAnalyzer = new GaitAnalyzer();
let gaitRenderer = null;
let gaitLoopId = null;

// ===== Initialization =====
async function init() {
  try {
    ui.setLoading(true, 10, 'Initializing TensorFlow.js...');

    // Wait for CDN scripts to load
    await waitForGlobals();
    
    // Set backend
    await tf.setBackend('webgl');
    await tf.ready();
    ui.setLoading(true, 30, 'WebGL backend ready');

    // Get DOM elements
    state.video = document.getElementById('video');
    state.canvas = document.getElementById('canvas');
    renderer = new Renderer(state.canvas);

    // Initialize gait waveform renderer
    const gaitCanvas = document.getElementById('gait-waveform-canvas');
    if (gaitCanvas) {
      gaitRenderer = new GaitRenderer(gaitCanvas);
    }

    ui.setLoading(true, 50, 'Loading MoveNet model...');

    // Load pose detection model
    await loadModel();
    ui.setLoading(true, 90, 'Model loaded. Preparing interface...');

    // Setup event listeners
    setupEventListeners();

    // Small delay for visual polish
    await new Promise(r => setTimeout(r, 500));
    ui.setLoading(true, 100, 'Ready!');
    
    await new Promise(r => setTimeout(r, 400));
    ui.setLoading(false);
    
    console.log('[Sentinel-Pose] Initialized successfully');
  } catch (error) {
    console.error('[Sentinel-Pose] Initialization error:', error);
    ui.setLoading(true, 0, `Error: ${error.message}. Refresh to retry.`);
  }
}

// ===== Wait for CDN globals =====
function waitForGlobals() {
  return new Promise((resolve, reject) => {
    let attempts = 0;
    const check = () => {
      if (tfReady() && pdReady()) {
        resolve();
      } else if (attempts > 50) {
        reject(new Error('TensorFlow.js failed to load from CDN'));
      } else {
        attempts++;
        setTimeout(check, 100);
      }
    };
    check();
  });
}

// ===== Model Loading =====
async function loadModel() {
  const modelConfig = {
    modelType: state.modelType === 'thunder'
      ? poseDetection.movenet.modelType.SINGLEPOSE_THUNDER
      : poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING,
  };

  state.detector = await poseDetection.createDetector(
    poseDetection.SupportedModels.MoveNet,
    modelConfig
  );

  console.log(`[Sentinel-Pose] MoveNet ${state.modelType} loaded`);
}

// ===== Camera Management =====
async function startCamera() {
  try {
    const constraints = {
      video: {
        facingMode: state.facingMode,
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 30 },
      },
      audio: false,
    };

    state.stream = await navigator.mediaDevices.getUserMedia(constraints);
    state.video.srcObject = state.stream;

    await new Promise((resolve) => {
      state.video.onloadedmetadata = () => {
        state.video.play();
        resolve();
      };
    });

    // Set canvas dimensions
    renderer.resize(state.video.videoWidth, state.video.videoHeight);

    // Hide overlay, show controls
    const overlay = document.getElementById('camera-overlay');
    if (overlay) overlay.classList.add('hidden');
    
    const perfBadge = document.getElementById('perf-badge');
    if (perfBadge) perfBadge.classList.add('visible');

    document.getElementById('btn-start-camera').disabled = true;
    document.getElementById('btn-stop-camera').disabled = false;

    // Start session
    ui.startSession();
    privacy.onCameraStart();
    ui.addPrivacyTimelineEvent('Camera started — processing locally only');
    state.lastFpsTime = performance.now();
    state.frameCount = 0;

    // Begin inference loop
    state.isRunning = true;
    inferenceLoop();

    console.log('[Sentinel-Pose] Camera started');
  } catch (error) {
    console.error('[Sentinel-Pose] Camera error:', error);
    ui.showAlert('Camera access denied. Please allow camera permissions.', 'warning');
  }
}

function stopCamera() {
  state.isRunning = false;

  if (state.animationId) {
    cancelAnimationFrame(state.animationId);
    state.animationId = null;
  }

  if (state.stream) {
    state.stream.getTracks().forEach(track => track.stop());
    state.stream = null;
  }

  state.video.srcObject = null;
  renderer.reset();

  // Show overlay
  const overlay = document.getElementById('camera-overlay');
  if (overlay) overlay.classList.remove('hidden');
  
  const perfBadge = document.getElementById('perf-badge');
  if (perfBadge) perfBadge.classList.remove('visible');

  document.getElementById('btn-start-camera').disabled = false;
  document.getElementById('btn-stop-camera').disabled = true;

  privacy.onCameraStop();
  ui.addPrivacyTimelineEvent('Camera stopped — all frame data purged');

  console.log('[Sentinel-Pose] Camera stopped');
}

async function flipCamera() {
  state.facingMode = state.facingMode === 'user' ? 'environment' : 'user';
  if (state.isRunning) {
    stopCamera();
    await startCamera();
  }
}

// ===== Inference Loop =====
async function inferenceLoop() {
  if (!state.isRunning || !state.detector || !state.video) return;

  const startTime = performance.now();

  try {
    // Run pose detection
    const poses = await state.detector.estimatePoses(state.video, {
      flipHorizontal: false,
    });

    if (poses && poses.length > 0) {
      const keypoints = poses[0].keypoints;

      // Analyze posture or exercise
      let analysisResult = null;

      if (ui.currentMode === 'exercise' && exerciseGuide.currentExercise) {
        const exerciseResult = exerciseGuide.analyzeFrame(keypoints);
        if (exerciseResult) {
          ui.updateExercise(exerciseResult);
          // Also update exercise time
          const timeEl = document.getElementById('exercise-time');
          if (timeEl) timeEl.textContent = exerciseGuide.getElapsedTime();
        }
      }
      
      // Always analyze posture for scores
      analysisResult = analyzer.analyze(keypoints);

      if (analysisResult) {
        // Update UI
        ui.updateScore(analysisResult.scores);
        ui.updateTrend(analyzer.getTrend());

        // Show corrections
        for (const correction of analysisResult.corrections) {
          if (correction.type !== 'good') {
            ui.addCorrection(correction);
            ui.showAlert(correction.message, 'warning');
          } else {
            ui.showAlert(correction.message, 'good');
          }
        }

        // Draw skeleton
        renderer.draw(keypoints, analysisResult.scores.overall);

        // Privacy tracking
        privacy.onFrameProcessed(analysisResult);
      } else {
        renderer.draw(keypoints, null);
        privacy.onFrameProcessed(null);
      }
    }

    // Update FPS
    state.frameCount++;
    const now = performance.now();
    if (now - state.lastFpsTime >= 1000) {
      state.fps = state.frameCount;
      state.frameCount = 0;
      state.lastFpsTime = now;
    }

    state.lastInferenceTime = Math.round(performance.now() - startTime);
    ui.updatePerformance(state.fps, state.lastInferenceTime);

    // Update privacy & session dashboards periodically
    if (state.frameCount % 10 === 0) {
      ui.updatePrivacyDashboard(privacy.getStats());
      ui.updateSessionStats(analyzer.getAverageScore());
    }

    // Update gait waveform if in gait mode
    if (ui.currentMode === 'gait' && gaitRenderer && sensorManager.isActive) {
      gaitRenderer.draw(
        gaitAnalyzer.getMagnitudeHistory(),
        gaitAnalyzer.getStepEvents()
      );
    }

  } catch (error) {
    console.error('[Sentinel-Pose] Inference error:', error);
  }

  // Continue loop
  state.animationId = requestAnimationFrame(inferenceLoop);
}

// ===== Gait Sensor Management =====
async function startGaitSensors() {
  const started = await sensorManager.start(
    // onMotionData callback — called ~60 times/second
    (frame) => {
      const metrics = gaitAnalyzer.processFrame(frame);
      if (metrics) {
        ui.updateGaitMetrics(metrics);

        // Render waveform
        if (gaitRenderer) {
          gaitRenderer.draw(
            gaitAnalyzer.getMagnitudeHistory(),
            gaitAnalyzer.getStepEvents()
          );
        }

        // Show gait feedback periodically
        if (gaitAnalyzer.totalSteps % 5 === 0 && gaitAnalyzer.totalSteps > 0) {
          const feedback = gaitAnalyzer.generateFeedback();
          for (const fb of feedback) {
            ui.updateGaitFeedback(fb.message);
            if (fb.type === 'warning' || fb.type === 'critical') {
              ui.showAlert(fb.message, 'warning');
            }
          }
        }

        // Update walking indicator
        ui.setWalkingDetected(metrics.walkingDetected);

        // Privacy tracking for IMU data
        privacy.onIMUFrameProcessed();
      }
    },
    null // no orientation callback needed
  );

  if (started) {
    ui.updateSensorStatus('active', 'Sensors Active');
    ui.addPrivacyTimelineEvent('Motion sensors started — processing locally only');
    privacy.addTimelineEvent('IMU sensors activated — raw data not stored');

    // Check for real data after a delay
    setTimeout(() => {
      if (sensorManager.isActive && !sensorManager.hasRealData()) {
        ui.updateSensorStatus('simulated', 'No IMU (Desktop)');
        ui.updateGaitFeedback('IMU sensors not available on this device. Use a phone for gait analysis, or use Chrome DevTools → Sensors to simulate.');
      }
    }, 1500);

    return true;
  } else {
    ui.updateSensorStatus('unavailable', 'Permission Denied');
    ui.showAlert('Sensor permission denied. Allow motion access.', 'warning');
    return false;
  }
}

function stopGaitSensors() {
  sensorManager.stop();
  gaitAnalyzer.reset();
  ui.updateSensorStatus('unavailable', 'Sensors Off');
  ui.setWalkingDetected(false);
  privacy.addTimelineEvent('IMU sensors stopped — all sensor data purged');
  ui.addPrivacyTimelineEvent('Motion sensors stopped — sensor data purged');
}

// ===== Event Listeners =====
function setupEventListeners() {
  // Camera controls
  document.getElementById('btn-start-camera')?.addEventListener('click', startCamera);
  document.getElementById('btn-stop-camera')?.addEventListener('click', stopCamera);
  document.getElementById('btn-flip-camera')?.addEventListener('click', flipCamera);
  document.getElementById('camera-overlay')?.addEventListener('click', startCamera);
  document.getElementById('btn-export-session')?.addEventListener('click', () => privacy.exportReport());

  // Mode switcher
  document.querySelectorAll('.mode-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const prevMode = ui.currentMode;
      ui.setMode(btn.dataset.mode);

      // Auto-start sensors when entering gait mode
      if (btn.dataset.mode === 'gait' && !sensorManager.isActive) {
        // Sensors require user gesture — the mode button click IS the gesture
        startGaitSensors();
      }

      // Stop sensors when leaving gait mode
      if (prevMode === 'gait' && btn.dataset.mode !== 'gait' && sensorManager.isActive) {
        stopGaitSensors();
      }
      
      if (btn.dataset.mode === 'calibrate' && state.isRunning) {
        ui.showAlert('Hold your ideal posture for calibration...', 'good');
        
        // Calibrate after a short delay
        setTimeout(async () => {
          if (state.detector && state.video && state.isRunning) {
            const poses = await state.detector.estimatePoses(state.video);
            if (poses && poses.length > 0) {
              const success = analyzer.calibrate(poses[0].keypoints);
              if (success) {
                ui.showAlert('✅ Calibrated! Your current pose is now the baseline.', 'good');
                privacy.addTimelineEvent('Posture baseline calibrated');
                ui.addPrivacyTimelineEvent('Posture baseline calibrated (keypoints only)');
              }
            }
          }
        }, 2000);
      }
    });
  });

  // Gait sensor enable button (important for iOS — needs user gesture)
  document.getElementById('btn-enable-sensors')?.addEventListener('click', async () => {
    if (sensorManager.isActive) {
      stopGaitSensors();
    } else {
      await startGaitSensors();
    }
  });

  // Exercise selection
  document.querySelectorAll('.exercise-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.exercise-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      exerciseGuide.startExercise(btn.dataset.exercise);
    });
  });

  // Clear corrections
  document.getElementById('clear-corrections')?.addEventListener('click', () => {
    ui.clearCorrections();
  });

  // Settings
  document.getElementById('settings-btn')?.addEventListener('click', () => {
    ui.toggleSettings(true);
  });
  document.getElementById('settings-close')?.addEventListener('click', () => {
    ui.toggleSettings(false);
  });
  document.getElementById('settings-modal')?.addEventListener('click', (e) => {
    if (e.target.id === 'settings-modal') ui.toggleSettings(false);
  });

  // Settings controls
  document.getElementById('sensitivity-slider')?.addEventListener('input', (e) => {
    analyzer.setSensitivity(parseInt(e.target.value));
  });

  document.getElementById('alert-frequency')?.addEventListener('change', (e) => {
    ui.alertFrequency = parseInt(e.target.value);
  });

  document.getElementById('show-skeleton')?.addEventListener('change', (e) => {
    renderer.setVisible(e.target.checked);
  });

  document.getElementById('model-select')?.addEventListener('change', async (e) => {
    const newModel = e.target.value;
    if (newModel !== state.modelType) {
      state.modelType = newModel;
      ui.showAlert(`Switching to MoveNet ${newModel}...`, 'good');
      await loadModel();
      ui.showAlert(`MoveNet ${newModel} loaded!`, 'good');
    }
  });

  // Keyboard shortcuts
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') ui.toggleSettings(false);
    if (e.key === ' ' && !state.isRunning) {
      e.preventDefault();
      startCamera();
    }
  });

  // Handle window resize
  window.addEventListener('resize', () => {
    ui.updateModeIndicator();
    if (state.video && state.video.videoWidth) {
      renderer.resize(state.video.videoWidth, state.video.videoHeight);
    }
  });
}

// ===== Start Application =====
init();
