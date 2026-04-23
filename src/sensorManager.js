/**
 * Sentinel-Pose — Sensor Manager
 * Wraps the DeviceMotion & DeviceOrientation browser APIs for cross-platform
 * accelerometer + gyroscope access. Handles iOS permission flow, sensor
 * availability detection, and desktop simulation fallback.
 */

export class SensorManager {
  constructor() {
    // Sensor state
    this.isActive = false;
    this.isAvailable = false;
    this.permissionGranted = false;

    // Latest readings
    this.acceleration = { x: 0, y: 0, z: 0 };
    this.accelerationWithGravity = { x: 0, y: 0, z: 0 };
    this.rotationRate = { alpha: 0, beta: 0, gamma: 0 };
    this.orientation = { alpha: 0, beta: 0, gamma: 0 };
    this.interval = 16; // ms between samples

    // Data buffer for analysis (rolling window)
    this.bufferSize = 300; // ~5 seconds at 60Hz
    this.buffer = [];

    // Callbacks
    this._onMotionData = null;
    this._onOrientationData = null;

    // Bound handlers
    this._handleMotion = this._onDeviceMotion.bind(this);
    this._handleOrientation = this._onDeviceOrientation.bind(this);

    // Check availability on construction
    this._checkAvailability();
  }

  /**
   * Check if device motion sensors are available
   */
  _checkAvailability() {
    this.isAvailable = (
      'DeviceMotionEvent' in window ||
      'DeviceOrientationEvent' in window
    );
  }

  /**
   * Request sensor permission (required on iOS 13+)
   * MUST be called from a user gesture (button click)
   */
  async requestPermission() {
    // iOS 13+ requires explicit permission
    if (typeof DeviceMotionEvent.requestPermission === 'function') {
      try {
        const motionPerm = await DeviceMotionEvent.requestPermission();
        if (motionPerm !== 'granted') {
          console.warn('[SensorManager] Motion permission denied');
          return false;
        }
      } catch (err) {
        console.error('[SensorManager] Permission error:', err);
        return false;
      }
    }

    if (typeof DeviceOrientationEvent.requestPermission === 'function') {
      try {
        const orientPerm = await DeviceOrientationEvent.requestPermission();
        if (orientPerm !== 'granted') {
          console.warn('[SensorManager] Orientation permission denied');
          return false;
        }
      } catch (err) {
        console.error('[SensorManager] Orientation permission error:', err);
        // Non-critical — motion is more important
      }
    }

    this.permissionGranted = true;
    return true;
  }

  /**
   * Start listening to sensor data
   * @param {Function} onMotionData - callback(motionFrame) for each frame
   * @param {Function} onOrientationData - callback(orientationFrame) 
   */
  async start(onMotionData, onOrientationData) {
    if (this.isActive) return true;

    if (!this.isAvailable) {
      console.warn('[SensorManager] Device motion sensors not available');
      return false;
    }

    // Request permission if needed (iOS)
    if (!this.permissionGranted) {
      const granted = await this.requestPermission();
      if (!granted && typeof DeviceMotionEvent.requestPermission === 'function') {
        return false;
      }
      // On non-iOS, permission is implicit
      this.permissionGranted = true;
    }

    this._onMotionData = onMotionData || null;
    this._onOrientationData = onOrientationData || null;

    window.addEventListener('devicemotion', this._handleMotion);
    window.addEventListener('deviceorientation', this._handleOrientation);

    this.isActive = true;
    this.buffer = [];
    console.log('[SensorManager] Sensors started');
    return true;
  }

  /**
   * Stop listening to sensor data
   */
  stop() {
    window.removeEventListener('devicemotion', this._handleMotion);
    window.removeEventListener('deviceorientation', this._handleOrientation);
    this.isActive = false;
    console.log('[SensorManager] Sensors stopped');
  }

  /**
   * Handle devicemotion event
   */
  _onDeviceMotion(event) {
    const acc = event.acceleration || {};
    const accG = event.accelerationIncludingGravity || {};
    const rot = event.rotationRate || {};

    this.acceleration = {
      x: acc.x || 0,
      y: acc.y || 0,
      z: acc.z || 0,
    };

    this.accelerationWithGravity = {
      x: accG.x || 0,
      y: accG.y || 0,
      z: accG.z || 0,
    };

    this.rotationRate = {
      alpha: rot.alpha || 0,
      beta: rot.beta || 0,
      gamma: rot.gamma || 0,
    };

    this.interval = event.interval || 16;

    // Build frame
    const frame = {
      timestamp: performance.now(),
      acceleration: { ...this.acceleration },
      accelerationWithGravity: { ...this.accelerationWithGravity },
      rotationRate: { ...this.rotationRate },
      interval: this.interval,
    };

    // Add to buffer
    this.buffer.push(frame);
    if (this.buffer.length > this.bufferSize) {
      this.buffer.shift();
    }

    // Notify callback
    if (this._onMotionData) {
      this._onMotionData(frame);
    }
  }

  /**
   * Handle deviceorientation event
   */
  _onDeviceOrientation(event) {
    this.orientation = {
      alpha: event.alpha || 0, // compass direction (0-360)
      beta: event.beta || 0,   // front-back tilt (-180 to 180)
      gamma: event.gamma || 0, // left-right tilt (-90 to 90)
    };

    if (this._onOrientationData) {
      this._onOrientationData({ ...this.orientation });
    }
  }

  /**
   * Check if sensors are producing real (non-zero) data.
   * Useful to detect desktop browsers where API exists but data is zero.
   */
  hasRealData() {
    if (this.buffer.length < 5) return false;
    const recent = this.buffer.slice(-5);
    const hasMotion = recent.some(f =>
      Math.abs(f.acceleration.x) > 0.01 ||
      Math.abs(f.acceleration.y) > 0.01 ||
      Math.abs(f.acceleration.z) > 0.01
    );
    return hasMotion;
  }

  /**
   * Get the last N frames from the buffer
   */
  getRecentFrames(count = 60) {
    return this.buffer.slice(-count);
  }

  /**
   * Get current sampling rate (Hz)
   */
  getSamplingRate() {
    if (this.buffer.length < 2) return 0;
    const recent = this.buffer.slice(-30);
    if (recent.length < 2) return 0;
    const totalTime = recent[recent.length - 1].timestamp - recent[0].timestamp;
    return totalTime > 0 ? Math.round((recent.length / totalTime) * 1000) : 0;
  }

  /**
   * Reset buffer
   */
  reset() {
    this.buffer = [];
  }
}
