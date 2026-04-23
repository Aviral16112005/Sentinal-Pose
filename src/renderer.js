/**
 * Sentinel-Pose — Canvas Renderer
 * Renders the detected skeleton on canvas with color-coded posture feedback.
 */

const KEYPOINT_CONNECTIONS = [
  [5, 6],   // shoulders
  [5, 7],   // left shoulder -> elbow
  [7, 9],   // left elbow -> wrist
  [6, 8],   // right shoulder -> elbow
  [8, 10],  // right elbow -> wrist
  [5, 11],  // left shoulder -> hip
  [6, 12],  // right shoulder -> hip
  [11, 12], // hips
  [11, 13], // left hip -> knee
  [13, 15], // left knee -> ankle
  [12, 14], // right hip -> knee
  [14, 16], // right knee -> ankle
  [0, 1],   // nose -> left eye
  [0, 2],   // nose -> right eye
  [1, 3],   // left eye -> left ear
  [2, 4],   // right eye -> right ear
];

// Color palette for score ranges
const SCORE_COLORS = {
  good: { joint: '#34d399', line: 'rgba(52, 211, 153, 0.6)', glow: 'rgba(52, 211, 153, 0.3)' },
  warn: { joint: '#fbbf24', line: 'rgba(251, 191, 36, 0.6)', glow: 'rgba(251, 191, 36, 0.3)' },
  bad:  { joint: '#f43f5e', line: 'rgba(244, 63, 94, 0.6)', glow: 'rgba(244, 63, 94, 0.3)' },
  neutral: { joint: '#818cf8', line: 'rgba(129, 140, 248, 0.5)', glow: 'rgba(129, 140, 248, 0.2)' },
};

export class Renderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.showSkeleton = true;
    this.jointRadius = 5;
    this.lineWidth = 3;
    this.minConfidence = 0.3;

    // Smoothed keypoint positions for interpolation
    this.smoothedKeypoints = null;
    this.smoothAlpha = 0.5;
  }

  /**
   * Set canvas dimensions to match video
   */
  resize(width, height) {
    this.canvas.width = width;
    this.canvas.height = height;
  }

  /**
   * Main render function
   */
  draw(keypoints, postureScore = null) {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

    if (!this.showSkeleton || !keypoints || keypoints.length === 0) return;

    // Mirror the canvas to match mirrored video
    this.ctx.save();
    this.ctx.translate(this.canvas.width, 0);
    this.ctx.scale(-1, 1);

    // Smooth keypoints
    const smoothed = this.smoothKeypoints(keypoints);

    // Determine color scheme based on posture score
    const colors = this.getColorsForScore(postureScore);

    // Draw connections first (under joints)
    this.drawConnections(smoothed, colors);

    // Draw joints
    this.drawJoints(smoothed, colors);

    this.ctx.restore();
  }

  /**
   * Smooth keypoint positions using EMA
   */
  smoothKeypoints(keypoints) {
    if (!this.smoothedKeypoints) {
      this.smoothedKeypoints = keypoints.map(kp => ({ ...kp }));
      return this.smoothedKeypoints;
    }

    this.smoothedKeypoints = keypoints.map((kp, i) => {
      const prev = this.smoothedKeypoints[i];
      if (!prev || kp.score < this.minConfidence) return { ...kp };
      return {
        ...kp,
        x: prev.x + this.smoothAlpha * (kp.x - prev.x),
        y: prev.y + this.smoothAlpha * (kp.y - prev.y),
      };
    });

    return this.smoothedKeypoints;
  }

  /**
   * Draw skeleton connections
   */
  drawConnections(keypoints, colors) {
    this.ctx.lineWidth = this.lineWidth;
    this.ctx.lineCap = 'round';

    for (const [i, j] of KEYPOINT_CONNECTIONS) {
      const kpA = keypoints[i];
      const kpB = keypoints[j];

      if (!kpA || !kpB || kpA.score < this.minConfidence || kpB.score < this.minConfidence) continue;

      // Create gradient for connection
      const gradient = this.ctx.createLinearGradient(kpA.x, kpA.y, kpB.x, kpB.y);
      gradient.addColorStop(0, colors.line);
      gradient.addColorStop(1, colors.line);

      // Glow effect
      this.ctx.save();
      this.ctx.shadowColor = colors.glow;
      this.ctx.shadowBlur = 8;
      this.ctx.strokeStyle = gradient;
      this.ctx.beginPath();
      this.ctx.moveTo(kpA.x, kpA.y);
      this.ctx.lineTo(kpB.x, kpB.y);
      this.ctx.stroke();
      this.ctx.restore();
    }
  }

  /**
   * Draw joints with glow effect
   */
  drawJoints(keypoints, colors) {
    for (const kp of keypoints) {
      if (!kp || kp.score < this.minConfidence) continue;

      // Outer glow
      this.ctx.save();
      this.ctx.shadowColor = colors.glow;
      this.ctx.shadowBlur = 12;
      this.ctx.fillStyle = colors.joint;
      this.ctx.beginPath();
      this.ctx.arc(kp.x, kp.y, this.jointRadius, 0, Math.PI * 2);
      this.ctx.fill();
      this.ctx.restore();

      // Inner bright center
      this.ctx.fillStyle = '#ffffff';
      this.ctx.beginPath();
      this.ctx.arc(kp.x, kp.y, this.jointRadius * 0.4, 0, Math.PI * 2);
      this.ctx.fill();
    }
  }

  /**
   * Get color scheme based on posture score
   */
  getColorsForScore(score) {
    if (score === null || score === undefined) return SCORE_COLORS.neutral;
    if (score >= 75) return SCORE_COLORS.good;
    if (score >= 45) return SCORE_COLORS.warn;
    return SCORE_COLORS.bad;
  }

  /**
   * Toggle skeleton visibility
   */
  setVisible(visible) {
    this.showSkeleton = visible;
    if (!visible) {
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    }
  }

  /**
   * Reset smoothed positions
   */
  reset() {
    this.smoothedKeypoints = null;
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }
}
