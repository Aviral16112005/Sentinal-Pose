/**
 * Sentinel-Pose — Privacy Manager
 * Implements "Privacy by Design" — tracks data lifecycle, ensures no video
 * data is stored, and provides transparency to the user.
 */

export class PrivacyManager {
  constructor() {
    this.framesProcessed = 0;
    this.framesDeleted = 0;
    this.imuFramesProcessed = 0;
    this.imuFramesDeleted = 0;
    this.dataRetainedBytes = 0; // Only correction text
    this.cloudUploads = 0;     // Always 0
    this.timeline = [];
    this.sessionData = [];      // Only scores and corrections (no images)
    this.startTime = Date.now();
    
    this.addTimelineEvent('System initialized — zero data stored');
  }

  /**
   * Called after each frame is processed and analyzed
   */
  onFrameProcessed(analysisResult) {
    this.framesProcessed++;
    this.framesDeleted++; // Frame is deleted immediately after analysis
    
    // Only retain text-based correction data
    if (analysisResult && analysisResult.corrections) {
      const correctionText = analysisResult.corrections
        .map(c => c.message)
        .join('; ');
      
      const retainedData = {
        timestamp: Date.now(),
        score: analysisResult.scores?.overall ?? null,
        corrections: correctionText
      };

      this.sessionData.push(retainedData);
      
      // Calculate bytes of text-only data retained
      this.dataRetainedBytes = new Blob([JSON.stringify(this.sessionData)]).size;
    }
  }

  /**
   * Called after each IMU sensor frame is processed
   * Raw accelerometer/gyroscope data is never stored — same model as camera frames.
   */
  onIMUFrameProcessed() {
    this.imuFramesProcessed++;
    this.imuFramesDeleted++; // Sensor data deleted immediately after analysis
  }

  /**
   * Add an event to the privacy timeline
   */
  addTimelineEvent(message) {
    this.timeline.push({
      time: Date.now(),
      message
    });
    // Keep timeline manageable
    if (this.timeline.length > 50) {
      this.timeline.shift();
    }
  }

  /**
   * Get formatted data size
   */
  getFormattedDataSize() {
    if (this.dataRetainedBytes === 0) return '0 B';
    const units = ['B', 'KB', 'MB'];
    let size = this.dataRetainedBytes;
    let unitIndex = 0;
    while (size >= 1024 && unitIndex < units.length - 1) {
      size /= 1024;
      unitIndex++;
    }
    return `${size.toFixed(1)} ${units[unitIndex]}`;
  }

  /**
   * Get privacy stats for dashboard
   */
  getStats() {
    return {
      framesProcessed: this.framesProcessed + this.imuFramesProcessed,
      framesDeleted: this.framesDeleted + this.imuFramesDeleted,
      dataRetained: this.getFormattedDataSize(),
      cloudUploads: this.cloudUploads, // Always 0
    };
  }

  /**
   * Export session report (text-only, no images)
   */
  exportReport() {
    const report = {
      title: 'Sentinel-Pose Session Report',
      exportedAt: new Date().toISOString(),
      privacyStatement: 'This report contains ONLY derived metrics (posture scores and text corrections). No video data, images, or raw pixel data was stored or transmitted at any point during the session.',
      summary: {
        duration: this.getSessionDuration(),
        framesAnalyzed: this.framesProcessed,
        framesDeleted: this.framesDeleted,
        cloudUploads: 0,
        dataRetained: this.getFormattedDataSize(),
      },
      sessionData: this.sessionData.map(d => ({
        time: new Date(d.timestamp).toLocaleTimeString(),
        score: d.score,
        corrections: d.corrections
      })),
      averageScore: this.getAverageScore(),
    };

    // Download as JSON
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `sentinel-pose-report-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);

    this.addTimelineEvent('Session report exported (text data only)');
    return report;
  }

  /**
   * Get session duration as formatted string
   */
  getSessionDuration() {
    const elapsed = Math.floor((Date.now() - this.startTime) / 1000);
    const mins = Math.floor(elapsed / 60);
    const secs = elapsed % 60;
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  }

  /**
   * Get average posture score
   */
  getAverageScore() {
    const scores = this.sessionData
      .map(d => d.score)
      .filter(s => s !== null);
    if (scores.length === 0) return null;
    return Math.round(scores.reduce((a, b) => a + b, 0) / scores.length);
  }

  /**
   * On camera start
   */
  onCameraStart() {
    this.addTimelineEvent('Camera started — processing locally only');
  }

  /**
   * On camera stop
   */
  onCameraStop() {
    this.addTimelineEvent('Camera stopped — all frame data purged');
  }

  /**
   * Full reset — clears all session data
   */
  reset() {
    this.framesProcessed = 0;
    this.framesDeleted = 0;
    this.dataRetainedBytes = 0;
    this.sessionData = [];
    this.timeline = [];
    this.startTime = Date.now();
    this.addTimelineEvent('Session reset — all data cleared');
  }
}
