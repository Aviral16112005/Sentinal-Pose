/**
 * Sentinel-Pose — Pose Analysis Engine
 * Analyzes MoveNet keypoints to evaluate posture quality.
 * 
 * Keypoint indices (MoveNet COCO):
 *  0: nose, 1: left_eye, 2: right_eye, 3: left_ear, 4: right_ear,
 *  5: left_shoulder, 6: right_shoulder, 7: left_elbow, 8: right_elbow,
 *  9: left_wrist, 10: right_wrist, 11: left_hip, 12: right_hip,
 * 13: left_knee, 14: right_knee, 15: left_ankle, 16: right_ankle
 */

const KEYPOINT = {
  NOSE: 0, LEFT_EYE: 1, RIGHT_EYE: 2, LEFT_EAR: 3, RIGHT_EAR: 4,
  LEFT_SHOULDER: 5, RIGHT_SHOULDER: 6, LEFT_ELBOW: 7, RIGHT_ELBOW: 8,
  LEFT_WRIST: 9, RIGHT_WRIST: 10, LEFT_HIP: 11, RIGHT_HIP: 12,
  LEFT_KNEE: 13, RIGHT_KNEE: 14, LEFT_ANKLE: 15, RIGHT_ANKLE: 16
};

// Ideal angle thresholds (in degrees/pixels normalized)
const DEFAULTS = {
  shoulderTiltThreshold: 8,    // degrees
  headTiltThreshold: 10,       // degrees
  forwardLeanThreshold: 0.08,  // normalized ratio
  backAngleThreshold: 15,      // degrees deviation from 180
};

export class PoseAnalyzer {
  constructor(sensitivity = 5) {
    this.sensitivity = sensitivity;
    this.smoothingAlpha = 0.3;
    this.history = [];
    this.maxHistory = 10;

    // Smoothed values
    this.smoothedScores = {
      shoulder: 100,
      head: 100,
      back: 100,
      lean: 100,
      overall: 100
    };

    // Correction state
    this.lastCorrection = null;
    this.corrections = [];

    // Calibration
    this.calibrated = false;
    this.calibrationData = null;

    this.updateThresholds();
  }

  /**
   * Update thresholds based on sensitivity (1=lenient, 10=strict)
   */
  updateThresholds() {
    const factor = 1 + (5 - this.sensitivity) * 0.15;
    this.thresholds = {
      shoulderTilt: DEFAULTS.shoulderTiltThreshold * factor,
      headTilt: DEFAULTS.headTiltThreshold * factor,
      forwardLean: DEFAULTS.forwardLeanThreshold * factor,
      backAngle: DEFAULTS.backAngleThreshold * factor,
    };
  }

  setSensitivity(value) {
    this.sensitivity = value;
    this.updateThresholds();
  }

  /**
   * Calibrate using current pose as "ideal"
   */
  calibrate(keypoints) {
    if (!this.hasValidKeypoints(keypoints)) return false;
    
    this.calibrationData = {
      shoulderAngle: this.calculateShoulderTilt(keypoints),
      headAngle: this.calculateHeadTilt(keypoints),
      leanRatio: this.calculateForwardLean(keypoints),
      backAngle: this.calculateBackAngle(keypoints),
      timestamp: Date.now()
    };
    this.calibrated = true;
    return true;
  }

  /**
   * Main analysis function — takes keypoints, returns posture assessment
   */
  analyze(keypoints) {
    if (!this.hasValidKeypoints(keypoints)) {
      return null;
    }

    // Calculate raw metrics
    const shoulderTilt = this.calculateShoulderTilt(keypoints);
    const headTilt = this.calculateHeadTilt(keypoints);
    const forwardLean = this.calculateForwardLean(keypoints);
    const backAngle = this.calculateBackAngle(keypoints);

    // Calculate deviations (from calibrated or ideal)
    const shoulderDev = this.calibrated
      ? Math.abs(shoulderTilt - this.calibrationData.shoulderAngle)
      : Math.abs(shoulderTilt);
    
    const headDev = this.calibrated
      ? Math.abs(headTilt - this.calibrationData.headAngle)
      : Math.abs(headTilt);
    
    const leanDev = this.calibrated
      ? Math.abs(forwardLean - this.calibrationData.leanRatio)
      : Math.abs(forwardLean);

    const backDev = this.calibrated
      ? Math.abs(backAngle - this.calibrationData.backAngle)
      : Math.abs(180 - backAngle);

    // Convert deviations to scores (0–100, higher is better)
    const shoulderScore = this.deviationToScore(shoulderDev, this.thresholds.shoulderTilt);
    const headScore = this.deviationToScore(headDev, this.thresholds.headTilt);
    const leanScore = this.deviationToScore(leanDev, this.thresholds.forwardLean);
    const backScore = this.deviationToScore(backDev, this.thresholds.backAngle);

    // Weighted overall score
    const overallScore = Math.round(
      shoulderScore * 0.25 +
      headScore * 0.25 +
      backScore * 0.30 +
      leanScore * 0.20
    );

    // Apply temporal smoothing
    this.smoothedScores = {
      shoulder: this.smooth('shoulder', shoulderScore),
      head: this.smooth('head', headScore),
      back: this.smooth('back', backScore),
      lean: this.smooth('lean', leanScore),
      overall: this.smooth('overall', overallScore),
    };

    // Generate corrections
    const corrections = this.generateCorrections({
      shoulderDev, headDev, leanDev, backDev,
      shoulderTilt, headTilt, forwardLean
    });

    // Store in history
    this.history.push({
      timestamp: Date.now(),
      scores: { ...this.smoothedScores },
      corrections
    });
    if (this.history.length > this.maxHistory) {
      this.history.shift();
    }

    return {
      scores: { ...this.smoothedScores },
      rawMetrics: { shoulderTilt, headTilt, forwardLean, backAngle },
      corrections,
      keypoints
    };
  }

  /**
   * Calculate shoulder tilt angle (degrees)
   */
  calculateShoulderTilt(kps) {
    const ls = kps[KEYPOINT.LEFT_SHOULDER];
    const rs = kps[KEYPOINT.RIGHT_SHOULDER];
    if (!ls || !rs || ls.score < 0.3 || rs.score < 0.3) return 0;
    return Math.atan2(rs.y - ls.y, rs.x - ls.x) * (180 / Math.PI);
  }

  /**
   * Calculate head tilt (degrees from vertical)
   */
  calculateHeadTilt(kps) {
    const nose = kps[KEYPOINT.NOSE];
    const ls = kps[KEYPOINT.LEFT_SHOULDER];
    const rs = kps[KEYPOINT.RIGHT_SHOULDER];
    if (!nose || !ls || !rs || nose.score < 0.3) return 0;

    const midShoulderX = (ls.x + rs.x) / 2;
    const midShoulderY = (ls.y + rs.y) / 2;
    const dx = nose.x - midShoulderX;
    const dy = midShoulderY - nose.y; // inverted because y increases downward
    
    const angle = Math.atan2(dx, dy) * (180 / Math.PI);
    return angle;
  }

  /**
   * Calculate forward lean (normalized ratio)
   */
  calculateForwardLean(kps) {
    const nose = kps[KEYPOINT.NOSE];
    const ls = kps[KEYPOINT.LEFT_SHOULDER];
    const rs = kps[KEYPOINT.RIGHT_SHOULDER];
    const lh = kps[KEYPOINT.LEFT_HIP];
    const rh = kps[KEYPOINT.RIGHT_HIP];

    if (!nose || !ls || !rs || nose.score < 0.3) return 0;
    
    const midShoulderX = (ls.x + rs.x) / 2;
    
    // Use hips as reference if available
    if (lh && rh && lh.score > 0.3 && rh.score > 0.3) {
      const midHipX = (lh.x + rh.x) / 2;
      const bodyHeight = Math.abs((ls.y + rs.y) / 2 - (lh.y + rh.y) / 2);
      return bodyHeight > 0 ? (midShoulderX - midHipX) / bodyHeight : 0;
    }
    
    // Fallback: use nose offset from shoulders
    const shoulderWidth = Math.abs(rs.x - ls.x);
    return shoulderWidth > 0 ? (nose.x - midShoulderX) / shoulderWidth : 0;
  }

  /**
   * Calculate back angle (shoulder-hip-knee angle in degrees)
   */
  calculateBackAngle(kps) {
    const ls = kps[KEYPOINT.LEFT_SHOULDER];
    const rs = kps[KEYPOINT.RIGHT_SHOULDER];
    const lh = kps[KEYPOINT.LEFT_HIP];
    const rh = kps[KEYPOINT.RIGHT_HIP];
    const lk = kps[KEYPOINT.LEFT_KNEE];
    const rk = kps[KEYPOINT.RIGHT_KNEE];

    if (!ls || !rs || !lh || !rh) return 180;
    if (ls.score < 0.3 || rs.score < 0.3 || lh.score < 0.3 || rh.score < 0.3) return 180;

    const shoulder = { x: (ls.x + rs.x) / 2, y: (ls.y + rs.y) / 2 };
    const hip = { x: (lh.x + rh.x) / 2, y: (lh.y + rh.y) / 2 };

    let knee;
    if (lk && rk && lk.score > 0.3 && rk.score > 0.3) {
      knee = { x: (lk.x + rk.x) / 2, y: (lk.y + rk.y) / 2 };
    } else {
      // If knees aren't visible, project downwards from hip
      knee = { x: hip.x, y: hip.y + (hip.y - shoulder.y) };
    }

    return this.angleBetween(shoulder, hip, knee);
  }

  /**
   * Calculate angle at point B formed by points A-B-C
   */
  angleBetween(a, b, c) {
    const ba = { x: a.x - b.x, y: a.y - b.y };
    const bc = { x: c.x - b.x, y: c.y - b.y };
    const dot = ba.x * bc.x + ba.y * bc.y;
    const magBA = Math.sqrt(ba.x * ba.x + ba.y * ba.y);
    const magBC = Math.sqrt(bc.x * bc.x + bc.y * bc.y);
    if (magBA === 0 || magBC === 0) return 180;
    const cosAngle = Math.max(-1, Math.min(1, dot / (magBA * magBC)));
    return Math.acos(cosAngle) * (180 / Math.PI);
  }

  /**
   * Convert deviation to a 0-100 score
   */
  deviationToScore(deviation, threshold) {
    if (deviation <= threshold * 0.5) return 100;
    if (deviation >= threshold * 3) return 0;
    const normalized = (deviation - threshold * 0.5) / (threshold * 2.5);
    return Math.round(Math.max(0, 100 * (1 - normalized * normalized)));
  }

  /**
   * Exponential moving average smoothing
   */
  smooth(key, value) {
    const prev = this.smoothedScores[key];
    return prev + this.smoothingAlpha * (value - prev);
  }

  /**
   * Generate human-readable correction feedback
   */
  generateCorrections({ shoulderDev, headDev, leanDev, backDev, shoulderTilt, headTilt, forwardLean }) {
    const corrections = [];

    if (shoulderDev > this.thresholds.shoulderTilt) {
      const direction = shoulderTilt > 0 ? 'right' : 'left';
      corrections.push({
        type: shoulderDev > this.thresholds.shoulderTilt * 2 ? 'critical' : 'warning',
        message: `Level your shoulders — tilting to the ${direction}`,
        area: 'shoulder'
      });
    }

    if (headDev > this.thresholds.headTilt) {
      const direction = headTilt > 0 ? 'right' : 'left';
      corrections.push({
        type: headDev > this.thresholds.headTilt * 2 ? 'critical' : 'warning',
        message: `Straighten your head — tilting to the ${direction}`,
        area: 'head'
      });
    }

    if (leanDev > this.thresholds.forwardLean) {
      const direction = forwardLean > 0 ? 'forward' : 'backward';
      corrections.push({
        type: leanDev > this.thresholds.forwardLean * 2 ? 'critical' : 'warning',
        message: `Reduce ${direction} lean — sit upright`,
        area: 'lean'
      });
    }

    if (backDev > this.thresholds.backAngle) {
      corrections.push({
        type: backDev > this.thresholds.backAngle * 2 ? 'critical' : 'warning',
        message: 'Straighten your back — maintain spinal alignment',
        area: 'back'
      });
    }

    if (corrections.length === 0) {
      corrections.push({
        type: 'good',
        message: 'Great posture! Keep it up 👍',
        area: 'overall'
      });
    }

    return corrections;
  }

  /**
   * Check if keypoints have enough valid data points
   */
  hasValidKeypoints(keypoints) {
    if (!keypoints || keypoints.length < 17) return false;
    const required = [KEYPOINT.LEFT_SHOULDER, KEYPOINT.RIGHT_SHOULDER, KEYPOINT.NOSE];
    return required.every(idx => keypoints[idx] && keypoints[idx].score > 0.2);
  }

  /**
   * Get trend direction over recent history
   */
  getTrend() {
    if (this.history.length < 3) return 'stable';
    const recent = this.history.slice(-5);
    const first = recent[0].scores.overall;
    const last = recent[recent.length - 1].scores.overall;
    const diff = last - first;
    if (diff > 5) return 'improving';
    if (diff < -5) return 'declining';
    return 'stable';
  }

  /**
   * Get average score across session
   */
  getAverageScore() {
    if (this.history.length === 0) return null;
    const sum = this.history.reduce((acc, h) => acc + h.scores.overall, 0);
    return Math.round(sum / this.history.length);
  }

  reset() {
    this.history = [];
    this.smoothedScores = { shoulder: 100, head: 100, back: 100, lean: 100, overall: 100 };
    this.calibrated = false;
    this.calibrationData = null;
  }
}
