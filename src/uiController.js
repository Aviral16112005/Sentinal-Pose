/**
 * Sentinel-Pose — UI Controller
 * Manages mode switching, metrics display, notifications, and settings.
 */

export class UIController {
  constructor() {
    this.currentMode = 'ergonomic';
    this.correctionItems = [];
    this.maxCorrections = 20;
    this.lastAlertTime = 0;
    this.alertFrequency = 3000;
    this.goodStreakStart = null;
    this.bestStreakDuration = 0;
    this.sessionStartTime = null;
    this.totalCorrections = 0;

    this.initModeIndicator();
  }

  /**
   * Initialize mode indicator position
   */
  initModeIndicator() {
    requestAnimationFrame(() => {
      this.updateModeIndicator();
    });
  }

  /**
   * Switch active mode
   */
  setMode(mode) {
    this.currentMode = mode;
    
    // Update button states
    document.querySelectorAll('.mode-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.mode === mode);
    });

    // Update mode indicator
    this.updateModeIndicator();

    // Toggle exercise panel
    const exercisePanel = document.getElementById('exercise-panel');
    if (exercisePanel) {
      exercisePanel.classList.toggle('hidden', mode !== 'exercise');
    }

    // Toggle gait panel
    const gaitPanel = document.getElementById('gait-panel');
    if (gaitPanel) {
      gaitPanel.classList.toggle('hidden', mode !== 'gait');
    }

    // In gait mode, hide posture-specific cards to bring gait panel to top
    const scoreCard = document.getElementById('score-card');
    const correctionsCard = document.querySelector('.corrections-card');
    if (scoreCard) {
      scoreCard.classList.toggle('hidden', mode === 'gait');
    }
    if (correctionsCard) {
      correctionsCard.classList.toggle('hidden', mode === 'gait');
    }

    // Show calibration overlay hint if calibrate mode
    const alert = document.getElementById('posture-alert');
    if (mode === 'calibrate' && alert) {
      this.showAlert('Stand in your ideal posture, then click "Calibrate"', 'good');
    }
  }

  /**
   * Update sliding mode indicator
   */
  updateModeIndicator() {
    const indicator = document.getElementById('mode-indicator');
    const activeBtn = document.querySelector('.mode-btn.active');
    if (!indicator || !activeBtn) return;

    const parent = activeBtn.parentElement;
    const parentRect = parent.getBoundingClientRect();
    const btnRect = activeBtn.getBoundingClientRect();

    indicator.style.width = `${btnRect.width}px`;
    indicator.style.transform = `translateX(${btnRect.left - parentRect.left - 4}px)`;
  }

  /**
   * Update posture score display
   */
  updateScore(scores) {
    if (!scores) return;

    const scoreValue = document.getElementById('score-value');
    const scoreLabel = document.getElementById('score-label');
    const scoreRingFill = document.getElementById('score-ring-fill');
    const scoreCard = document.getElementById('score-card');

    const overall = Math.round(scores.overall);

    // Update number
    if (scoreValue) scoreValue.textContent = overall;

    // Update label
    if (scoreLabel) {
      if (overall >= 80) scoreLabel.textContent = 'EXCELLENT';
      else if (overall >= 60) scoreLabel.textContent = 'GOOD';
      else if (overall >= 40) scoreLabel.textContent = 'FAIR';
      else scoreLabel.textContent = 'POOR';
    }

    // Update ring
    if (scoreRingFill) {
      const circumference = 439.82;
      const offset = circumference - (overall / 100) * circumference;
      scoreRingFill.style.strokeDashoffset = offset;

      // Update color
      if (overall >= 75) {
        scoreRingFill.style.stroke = '#34d399';
      } else if (overall >= 45) {
        scoreRingFill.style.stroke = '#fbbf24';
      } else {
        scoreRingFill.style.stroke = '#f43f5e';
      }
    }

    // Update score card class for color theming
    if (scoreCard) {
      scoreCard.classList.remove('score-good', 'score-warn', 'score-bad');
      if (overall >= 75) scoreCard.classList.add('score-good');
      else if (overall >= 45) scoreCard.classList.add('score-warn');
      else scoreCard.classList.add('score-bad');
    }

    // Update detail bars
    this.updateDetailBar('shoulder-bar', scores.shoulder);
    this.updateDetailBar('head-bar', scores.head);
    this.updateDetailBar('back-bar', scores.back);
    this.updateDetailBar('lean-bar', scores.lean);

    // Track good posture streak
    if (overall >= 75) {
      if (!this.goodStreakStart) this.goodStreakStart = Date.now();
      const streak = Math.floor((Date.now() - this.goodStreakStart) / 1000);
      if (streak > this.bestStreakDuration) {
        this.bestStreakDuration = streak;
      }
    } else {
      this.goodStreakStart = null;
    }
  }

  /**
   * Update individual detail bar
   */
  updateDetailBar(id, score) {
    const bar = document.getElementById(id);
    if (!bar) return;
    bar.style.width = `${Math.round(score)}%`;

    // Color based on score
    if (score >= 75) {
      bar.style.background = 'linear-gradient(90deg, #059669, #34d399)';
    } else if (score >= 45) {
      bar.style.background = 'linear-gradient(90deg, #d97706, #fbbf24)';
    } else {
      bar.style.background = 'linear-gradient(90deg, #dc2626, #f43f5e)';
    }
  }

  /**
   * Add correction to the feed
   */
  addCorrection(correction) {
    const list = document.getElementById('corrections-list');
    if (!list) return;

    // Remove empty state
    const empty = list.querySelector('.correction-empty');
    if (empty) empty.remove();

    // Create correction item
    const item = document.createElement('div');
    item.className = `correction-item ${correction.type}`;
    
    const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    item.innerHTML = `
      <span class="correction-time">${time}</span>
      <span>${correction.message}</span>
    `;

    // Prepend (newest first)
    list.insertBefore(item, list.firstChild);
    this.totalCorrections++;

    // Limit items
    while (list.children.length > this.maxCorrections) {
      list.removeChild(list.lastChild);
    }
  }

  /**
   * Clear corrections feed
   */
  clearCorrections() {
    const list = document.getElementById('corrections-list');
    if (!list) return;
    list.innerHTML = `
      <div class="correction-empty">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" class="empty-icon"><path d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
        <p>Corrections cleared.</p>
      </div>
    `;
  }

  /**
   * Show posture alert overlay
   */
  showAlert(message, type = 'warning') {
    const alert = document.getElementById('posture-alert');
    const alertText = document.getElementById('alert-text');
    if (!alert || !alertText) return;

    // Throttle alerts
    const now = Date.now();
    if (now - this.lastAlertTime < this.alertFrequency) return;
    this.lastAlertTime = now;

    alertText.textContent = message;
    alert.classList.remove('good');
    if (type === 'good') alert.classList.add('good');
    alert.classList.add('visible');

    // Auto-hide
    clearTimeout(this._alertTimeout);
    this._alertTimeout = setTimeout(() => {
      alert.classList.remove('visible');
    }, 2500);
  }

  /**
   * Update privacy dashboard
   */
  updatePrivacyDashboard(stats) {
    this.setTextContent('frames-processed', stats.framesProcessed.toLocaleString());
    this.setTextContent('frames-deleted', stats.framesDeleted.toLocaleString());
    this.setTextContent('data-retained', stats.dataRetained);
    this.setTextContent('cloud-uploads', stats.cloudUploads);
  }

  /**
   * Add privacy timeline event
   */
  addPrivacyTimelineEvent(message) {
    const timeline = document.getElementById('privacy-timeline');
    if (!timeline) return;

    const event = document.createElement('div');
    event.className = 'timeline-event';
    event.innerHTML = `
      <div class="timeline-dot"></div>
      <span>${message}</span>
    `;
    timeline.insertBefore(event, timeline.firstChild);

    // Limit events
    while (timeline.children.length > 10) {
      timeline.removeChild(timeline.lastChild);
    }
  }

  /**
   * Update session stats
   */
  updateSessionStats(avgScore) {
    if (this.sessionStartTime) {
      const elapsed = Math.floor((Date.now() - this.sessionStartTime) / 1000);
      const mins = Math.floor(elapsed / 60);
      const secs = elapsed % 60;
      this.setTextContent('session-duration', `${mins}:${secs.toString().padStart(2, '0')}`);
    }

    this.setTextContent('avg-score', avgScore !== null ? avgScore : '--');
    this.setTextContent('total-corrections', this.totalCorrections);
    this.setTextContent('best-streak', `${this.bestStreakDuration}s`);
  }

  /**
   * Update score trend badge
   */
  updateTrend(trend) {
    const badge = document.getElementById('score-trend');
    if (!badge) return;
    
    const labels = {
      improving: '📈 Improving',
      declining: '📉 Declining',
      stable: '➡️ Stable'
    };
    badge.textContent = labels[trend] || '--';
  }

  /**
   * Update exercise panel
   */
  updateExercise(exerciseResult) {
    if (!exerciseResult) return;
    this.setTextContent('rep-count', exerciseResult.reps);
    this.setTextContent('form-score', exerciseResult.formScore !== null ? `${exerciseResult.formScore}%` : '--');
    
    const feedback = document.getElementById('exercise-feedback');
    if (feedback) {
      feedback.querySelector('p').textContent = exerciseResult.feedback;
    }
  }

  /**
   * Update performance badge
   */
  updatePerformance(fps, latency) {
    this.setTextContent('fps-display', `${fps} FPS`);
    this.setTextContent('latency-display', `${latency}ms`);
  }

  /**
   * Start session timer
   */
  startSession() {
    this.sessionStartTime = Date.now();
    this.totalCorrections = 0;
    this.bestStreakDuration = 0;
    this.goodStreakStart = null;
  }

  /**
   * Update gait metrics display
   */
  updateGaitMetrics(metrics) {
    if (!metrics) return;

    // Update score ring
    const scoreValue = document.getElementById('gait-score-value');
    const ringFill = document.getElementById('gait-ring-fill');
    if (scoreValue) scoreValue.textContent = metrics.overallScore || '--';
    if (ringFill) {
      const circumference = 314.16;
      const offset = circumference - (metrics.overallScore / 100) * circumference;
      ringFill.style.strokeDashoffset = offset;

      if (metrics.overallScore >= 75) ringFill.style.stroke = '#34d399';
      else if (metrics.overallScore >= 45) ringFill.style.stroke = '#fbbf24';
      else ringFill.style.stroke = '#f43f5e';
    }

    // Update metric cards
    this.setTextContent('gait-step-count', metrics.stepCount);
    this.setTextContent('gait-cadence', metrics.cadence > 0 ? metrics.cadence : '--');
    this.setTextContent('gait-symmetry', metrics.symmetry > 0 && metrics.stepCount > 4 ? `${metrics.symmetry}%` : '--');
    this.setTextContent('gait-balance', metrics.balance > 0 ? metrics.balance : '--');

    // Update detail bars
    if (metrics.stepCount > 4) {
      // Cadence bar: 0-150 SPM range, ideal is 100-120
      const cadencePct = Math.min(100, (metrics.cadence / 140) * 100);
      this.updateDetailBar('gait-cadence-bar', cadencePct);
      this.updateDetailBar('gait-symmetry-bar', metrics.symmetry);
      this.updateDetailBar('gait-balance-bar', metrics.balance);
      this.updateDetailBar('gait-regularity-bar', metrics.regularity);
    }
  }

  /**
   * Update gait feedback message
   */
  updateGaitFeedback(message) {
    const el = document.getElementById('gait-feedback');
    if (el) {
      el.querySelector('p').textContent = message;
    }
  }

  /**
   * Update sensor status indicator
   */
  updateSensorStatus(status, label) {
    const dot = document.getElementById('sensor-dot');
    const text = document.getElementById('sensor-status-text');
    const btn = document.getElementById('btn-enable-sensors');

    if (dot) {
      dot.className = 'sensor-dot';
      if (status === 'active') dot.classList.add('active');
      else if (status === 'simulated') dot.classList.add('simulated');
      else dot.classList.add('unavailable');
    }
    if (text) text.textContent = label;
    if (btn) {
      const span = btn.querySelector('span');
      if (span) span.textContent = status === 'active' ? 'Disable Sensors' : 'Enable Motion Sensors';
    }
  }

  /**
   * Show/hide walking detected indicator
   */
  setWalkingDetected(detected) {
    const indicator = document.getElementById('walking-indicator');
    if (indicator) {
      indicator.classList.toggle('hidden', !detected);
    }
  }

  /**
   * Show/hide loading screen
   */
  setLoading(show, progress = 0, status = '') {
    const screen = document.getElementById('loading-screen');
    const bar = document.getElementById('loading-bar');
    const statusEl = document.getElementById('loading-status');

    if (!screen) return;

    if (show) {
      screen.classList.remove('fade-out');
      if (bar) bar.style.width = `${progress}%`;
      if (statusEl) statusEl.textContent = status;
    } else {
      screen.classList.add('fade-out');
      const app = document.getElementById('app');
      if (app) app.classList.remove('hidden');
    }
  }

  /**
   * Toggle settings modal
   */
  toggleSettings(show) {
    const modal = document.getElementById('settings-modal');
    if (modal) modal.classList.toggle('hidden', !show);
  }

  /**
   * Helper: set text content by ID
   */
  setTextContent(id, value) {
    const el = document.getElementById(id);
    if (el) el.textContent = value;
  }
}
