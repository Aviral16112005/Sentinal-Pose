/**
 * Sentinel-Pose — Gait Analysis Engine
 * Processes accelerometer + gyroscope data to detect steps, calculate
 * cadence, stride symmetry, balance score, and overall gait quality.
 *
 * Algorithm pipeline:
 *   Raw IMU Data → Low-Pass Filter → Magnitude → Peak Detection → Metrics
 *
 * No ML model needed — pure signal processing.
 */

export class GaitAnalyzer {
  constructor() {
    // === Filter state ===
    this.filterAlpha = 0.25; // low-pass filter coefficient (0-1, lower = smoother)
    this.filteredMag = null;
    this.filteredAcc = { x: 0, y: 0, z: 0 };

    // === Step detection ===
    this.stepThreshold = 1.8;      // Acceleration magnitude threshold above gravity baseline
    this.minStepInterval = 280;    // Min ms between steps (prevents double-counting)
    this.steps = [];               // Array of { timestamp, peakMagnitude }
    this.totalSteps = 0;
    this._aboveThreshold = false;
    this._peakValue = 0;
    this._peakTimestamp = 0;

    // === Magnitude history (for waveform rendering) ===
    this.magnitudeHistory = [];
    this.maxHistoryLength = 300;   // ~5 seconds at 60Hz

    // === Lateral acceleration history (for balance) ===
    this.lateralHistory = [];
    this.maxLateralHistory = 180;  // ~3 seconds

    // === Gait metrics (smoothed) ===
    this.metrics = {
      cadence: 0,           // steps per minute
      symmetry: 100,        // left/right symmetry percentage
      balance: 100,         // balance score (0-100)
      regularity: 100,      // step timing regularity (0-100)
      overallScore: 0,      // weighted overall score
      stepCount: 0,
      avgImpactForce: 0,    // average peak magnitude on step
      walkingDetected: false,
    };

    // Smoothed metrics for UI
    this._smoothedMetrics = { ...this.metrics };
    this._smoothAlpha = 0.15;

    // === Gravity baseline ===
    this.gravityMagnitude = 9.81;
    this._gravityCalibrated = false;
    this._gravityBuffer = [];
    this._gravityCalibrationSamples = 30;

    // === Walking detection ===
    this._recentMagnitudes = [];
    this._walkingCheckWindow = 60; // frames
    this._walkingVarianceThreshold = 0.5;
  }

  /**
   * Process one frame of IMU data
   * @param {Object} frame - { timestamp, acceleration: {x,y,z}, accelerationWithGravity: {x,y,z} }
   * @returns {Object|null} - Updated metrics or null if not enough data
   */
  processFrame(frame) {
    const { acceleration, accelerationWithGravity, timestamp } = frame;

    // Use acceleration without gravity if available, otherwise strip gravity from raw
    let acc = acceleration;
    if (Math.abs(acc.x) < 0.001 && Math.abs(acc.y) < 0.001 && Math.abs(acc.z) < 0.001) {
      // Acceleration without gravity is zero — sensor doesn't separate gravity
      // Use accelerationWithGravity and subtract calibrated gravity
      acc = accelerationWithGravity;
      this._calibrateGravity(acc);
    }

    // Low-pass filter the acceleration
    this.filteredAcc.x = this._lowPass(this.filteredAcc.x, acc.x);
    this.filteredAcc.y = this._lowPass(this.filteredAcc.y, acc.y);
    this.filteredAcc.z = this._lowPass(this.filteredAcc.z, acc.z);

    // Calculate magnitude (total movement intensity)
    const magnitude = Math.sqrt(
      this.filteredAcc.x ** 2 +
      this.filteredAcc.y ** 2 +
      this.filteredAcc.z ** 2
    );

    // For step detection, calculate deviation from gravity
    const deviationFromGravity = Math.abs(magnitude - this.gravityMagnitude);

    // Store in magnitude history (for waveform rendering)
    this.magnitudeHistory.push({ timestamp, value: magnitude, deviation: deviationFromGravity });
    if (this.magnitudeHistory.length > this.maxHistoryLength) {
      this.magnitudeHistory.shift();
    }

    // Store lateral acceleration (X-axis, for balance)
    this.lateralHistory.push({ timestamp, value: this.filteredAcc.x });
    if (this.lateralHistory.length > this.maxLateralHistory) {
      this.lateralHistory.shift();
    }

    // Detect walking
    this._recentMagnitudes.push(deviationFromGravity);
    if (this._recentMagnitudes.length > this._walkingCheckWindow) {
      this._recentMagnitudes.shift();
    }
    this.metrics.walkingDetected = this._isWalking();

    // Step detection (peak detection algorithm)
    this._detectStep(deviationFromGravity, timestamp, magnitude);

    // Update all gait metrics
    this._updateMetrics();

    // Smooth metrics for UI
    this._smoothMetrics();

    return this.getMetrics();
  }

  /**
   * Low-pass filter (exponential moving average)
   */
  _lowPass(previous, current) {
    return previous + this.filterAlpha * (current - previous);
  }

  /**
   * Calibrate gravity magnitude from initial stationary readings
   */
  _calibrateGravity(accWithGravity) {
    if (this._gravityCalibrated) return;

    const mag = Math.sqrt(accWithGravity.x ** 2 + accWithGravity.y ** 2 + accWithGravity.z ** 2);
    this._gravityBuffer.push(mag);

    if (this._gravityBuffer.length >= this._gravityCalibrationSamples) {
      this.gravityMagnitude = this._gravityBuffer.reduce((a, b) => a + b, 0) / this._gravityBuffer.length;
      this._gravityCalibrated = true;
      console.log(`[GaitAnalyzer] Gravity calibrated: ${this.gravityMagnitude.toFixed(3)} m/s²`);
    }
  }

  /**
   * Detect walking based on acceleration variance
   */
  _isWalking() {
    if (this._recentMagnitudes.length < 30) return false;
    const mean = this._recentMagnitudes.reduce((a, b) => a + b, 0) / this._recentMagnitudes.length;
    const variance = this._recentMagnitudes.reduce((sum, v) => sum + (v - mean) ** 2, 0) / this._recentMagnitudes.length;
    return variance > this._walkingVarianceThreshold;
  }

  /**
   * Peak detection for step counting
   * A step is registered when the deviation signal:
   * 1. Rises above the threshold
   * 2. Reaches a local peak
   * 3. Falls back below threshold
   * 4. Sufficient time has passed since the last step
   */
  _detectStep(deviation, timestamp, rawMagnitude) {
    if (deviation > this.stepThreshold) {
      if (!this._aboveThreshold) {
        // Rising edge — entered above threshold
        this._aboveThreshold = true;
        this._peakValue = deviation;
        this._peakTimestamp = timestamp;
      } else if (deviation > this._peakValue) {
        // New peak while above threshold
        this._peakValue = deviation;
        this._peakTimestamp = timestamp;
      }
    } else {
      if (this._aboveThreshold) {
        // Falling edge — dropped below threshold → step completed
        this._aboveThreshold = false;

        const lastStepTime = this.steps.length > 0 ? this.steps[this.steps.length - 1].timestamp : 0;
        const timeSinceLastStep = this._peakTimestamp - lastStepTime;

        if (timeSinceLastStep >= this.minStepInterval) {
          this.steps.push({
            timestamp: this._peakTimestamp,
            peakMagnitude: this._peakValue,
          });
          this.totalSteps++;

          // Keep only last 100 steps for analysis
          if (this.steps.length > 100) {
            this.steps.shift();
          }
        }

        this._peakValue = 0;
      }
    }
  }

  /**
   * Update all gait metrics from step history
   */
  _updateMetrics() {
    this.metrics.stepCount = this.totalSteps;

    if (this.steps.length < 3) {
      // Not enough data yet
      return;
    }

    // === Cadence (steps per minute) ===
    const recentSteps = this.steps.slice(-20); // last 20 steps
    if (recentSteps.length >= 2) {
      const intervals = [];
      for (let i = 1; i < recentSteps.length; i++) {
        intervals.push(recentSteps[i].timestamp - recentSteps[i - 1].timestamp);
      }
      const avgInterval = intervals.reduce((a, b) => a + b, 0) / intervals.length;
      this.metrics.cadence = avgInterval > 0 ? Math.round(60000 / avgInterval) : 0;

      // === Step Regularity ===
      if (intervals.length >= 3) {
        const mean = avgInterval;
        const stdDev = Math.sqrt(
          intervals.reduce((sum, v) => sum + (v - mean) ** 2, 0) / intervals.length
        );
        const cv = mean > 0 ? (stdDev / mean) * 100 : 0; // coefficient of variation
        this.metrics.regularity = Math.round(Math.max(0, Math.min(100, 100 - cv * 5)));
      }

      // === Stride Symmetry ===
      // Stride = every other step interval (left→left or right→right)
      if (recentSteps.length >= 5) {
        const oddIntervals = [];  // steps 1→2, 3→4, ... (left foot)
        const evenIntervals = []; // steps 2→3, 4→5, ... (right foot)

        for (let i = 1; i < recentSteps.length; i++) {
          const interval = recentSteps[i].timestamp - recentSteps[i - 1].timestamp;
          if (i % 2 === 1) oddIntervals.push(interval);
          else evenIntervals.push(interval);
        }

        if (oddIntervals.length > 0 && evenIntervals.length > 0) {
          const avgOdd = oddIntervals.reduce((a, b) => a + b, 0) / oddIntervals.length;
          const avgEven = evenIntervals.reduce((a, b) => a + b, 0) / evenIntervals.length;
          const maxAvg = Math.max(avgOdd, avgEven);
          this.metrics.symmetry = maxAvg > 0
            ? Math.round(Math.max(0, Math.min(100, (1 - Math.abs(avgOdd - avgEven) / maxAvg) * 100)))
            : 100;
        }
      }
    }

    // === Balance (lateral sway) ===
    if (this.lateralHistory.length >= 30) {
      const lateralValues = this.lateralHistory.map(h => h.value);
      const rms = Math.sqrt(
        lateralValues.reduce((sum, v) => sum + v * v, 0) / lateralValues.length
      );
      // Lower RMS = better balance. Scale: 0 RMS=100, 3+ RMS=0
      this.metrics.balance = Math.round(Math.max(0, Math.min(100, 100 - rms * 33)));
    }

    // === Average Impact Force ===
    if (this.steps.length >= 2) {
      const recentImpacts = this.steps.slice(-10).map(s => s.peakMagnitude);
      this.metrics.avgImpactForce = recentImpacts.reduce((a, b) => a + b, 0) / recentImpacts.length;
    }

    // === Overall Score (weighted) ===
    if (this.metrics.cadence > 0) {
      // Cadence score: ideal is 100-120 SPM
      let cadenceScore = 100;
      if (this.metrics.cadence < 80 || this.metrics.cadence > 140) cadenceScore = 50;
      else if (this.metrics.cadence < 90 || this.metrics.cadence > 130) cadenceScore = 70;
      else if (this.metrics.cadence < 100 || this.metrics.cadence > 120) cadenceScore = 85;

      this.metrics.overallScore = Math.round(
        cadenceScore * 0.20 +
        this.metrics.symmetry * 0.30 +
        this.metrics.balance * 0.25 +
        this.metrics.regularity * 0.25
      );
    }
  }

  /**
   * Smooth metrics for UI display
   */
  _smoothMetrics() {
    const a = this._smoothAlpha;
    for (const key of ['cadence', 'symmetry', 'balance', 'regularity', 'overallScore']) {
      this._smoothedMetrics[key] = this._smoothedMetrics[key] + a * (this.metrics[key] - this._smoothedMetrics[key]);
    }
    // Don't smooth these
    this._smoothedMetrics.stepCount = this.metrics.stepCount;
    this._smoothedMetrics.walkingDetected = this.metrics.walkingDetected;
    this._smoothedMetrics.avgImpactForce = this.metrics.avgImpactForce;
  }

  /**
   * Get smoothed metrics for UI display
   */
  getMetrics() {
    return {
      cadence: Math.round(this._smoothedMetrics.cadence),
      symmetry: Math.round(this._smoothedMetrics.symmetry),
      balance: Math.round(this._smoothedMetrics.balance),
      regularity: Math.round(this._smoothedMetrics.regularity),
      overallScore: Math.round(this._smoothedMetrics.overallScore),
      stepCount: this._smoothedMetrics.stepCount,
      avgImpactForce: this.metrics.avgImpactForce,
      walkingDetected: this._smoothedMetrics.walkingDetected,
    };
  }

  /**
   * Get acceleration magnitude history for waveform rendering
   */
  getMagnitudeHistory() {
    return this.magnitudeHistory;
  }

  /**
   * Get step events for rendering markers
   */
  getStepEvents() {
    return this.steps;
  }

  /**
   * Generate gait feedback messages
   */
  generateFeedback() {
    const m = this.metrics;
    const feedback = [];

    if (!m.walkingDetected) {
      return [{ type: 'info', message: 'Start walking to begin gait analysis', area: 'gait' }];
    }

    if (m.stepCount < 5) {
      return [{ type: 'info', message: 'Keep walking — collecting data...', area: 'gait' }];
    }

    // Cadence feedback
    if (m.cadence > 0) {
      if (m.cadence >= 100 && m.cadence <= 120) {
        feedback.push({ type: 'good', message: `Great cadence: ${m.cadence} SPM 👍`, area: 'cadence' });
      } else if (m.cadence < 90) {
        feedback.push({ type: 'warning', message: `Cadence low (${m.cadence} SPM) — try walking faster`, area: 'cadence' });
      } else if (m.cadence > 130) {
        feedback.push({ type: 'warning', message: `Cadence high (${m.cadence} SPM) — slow down slightly`, area: 'cadence' });
      }
    }

    // Symmetry feedback
    if (m.symmetry < 85) {
      feedback.push({ type: 'critical', message: `Gait asymmetry detected (${m.symmetry}%) — possible compensation`, area: 'symmetry' });
    } else if (m.symmetry < 92) {
      feedback.push({ type: 'warning', message: `Slight asymmetry in stride (${m.symmetry}%)`, area: 'symmetry' });
    }

    // Balance feedback
    if (m.balance < 60) {
      feedback.push({ type: 'critical', message: `Excessive lateral sway — focus on core stability`, area: 'balance' });
    } else if (m.balance < 80) {
      feedback.push({ type: 'warning', message: `Moderate lateral sway detected`, area: 'balance' });
    }

    // Regularity feedback
    if (m.regularity < 70) {
      feedback.push({ type: 'warning', message: `Irregular step timing — try maintaining a steady pace`, area: 'regularity' });
    }

    if (feedback.length === 0) {
      feedback.push({ type: 'good', message: `Excellent gait pattern! Score: ${m.overallScore}/100`, area: 'overall' });
    }

    return feedback;
  }

  /**
   * Reset all state
   */
  reset() {
    this.filteredMag = null;
    this.filteredAcc = { x: 0, y: 0, z: 0 };
    this.steps = [];
    this.totalSteps = 0;
    this._aboveThreshold = false;
    this._peakValue = 0;
    this._peakTimestamp = 0;
    this.magnitudeHistory = [];
    this.lateralHistory = [];
    this._recentMagnitudes = [];
    this.metrics = {
      cadence: 0, symmetry: 100, balance: 100, regularity: 100,
      overallScore: 0, stepCount: 0, avgImpactForce: 0, walkingDetected: false,
    };
    this._smoothedMetrics = { ...this.metrics };
    this._gravityCalibrated = false;
    this._gravityBuffer = [];
  }
}
