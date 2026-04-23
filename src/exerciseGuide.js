/**
 * Sentinel-Pose — Exercise Guide
 * Physical therapy exercise definitions, rep counting, and form analysis.
 */

const KEYPOINT = {
  NOSE: 0, LEFT_EYE: 1, RIGHT_EYE: 2, LEFT_EAR: 3, RIGHT_EAR: 4,
  LEFT_SHOULDER: 5, RIGHT_SHOULDER: 6, LEFT_ELBOW: 7, RIGHT_ELBOW: 8,
  LEFT_WRIST: 9, RIGHT_WRIST: 10, LEFT_HIP: 11, RIGHT_HIP: 12,
  LEFT_KNEE: 13, RIGHT_KNEE: 14, LEFT_ANKLE: 15, RIGHT_ANKLE: 16
};

// Exercise definitions
const EXERCISES = {
  squat: {
    name: 'Squats',
    emoji: '🏋️',
    description: 'Stand with feet shoulder-width apart. Lower your body by bending knees, keeping back straight.',
    tips: [
      'Keep your knees behind your toes',
      'Maintain a straight back',
      'Go parallel or below',
      'Push through your heels'
    ],
    requiredKeypoints: [KEYPOINT.LEFT_HIP, KEYPOINT.RIGHT_HIP, KEYPOINT.LEFT_KNEE, KEYPOINT.RIGHT_KNEE, KEYPOINT.LEFT_ANKLE, KEYPOINT.RIGHT_ANKLE],
  },
  'shoulder-raise': {
    name: 'Shoulder Raises',
    emoji: '💪',
    description: 'Stand tall. Raise both arms laterally to shoulder height, then lower slowly.',
    tips: [
      'Keep arms straight but not locked',
      'Raise to shoulder height',
      'Control the descent',
      'Keep shoulders down'
    ],
    requiredKeypoints: [KEYPOINT.LEFT_SHOULDER, KEYPOINT.RIGHT_SHOULDER, KEYPOINT.LEFT_WRIST, KEYPOINT.RIGHT_WRIST],
  },
  'neck-stretch': {
    name: 'Neck Stretch',
    emoji: '🧘',
    description: 'Slowly tilt your head to each side, bringing your ear toward your shoulder.',
    tips: [
      'Move slowly and gently',
      'Hold each side for 15-30 seconds',
      'Keep shoulders relaxed and down',
      'Breathe deeply'
    ],
    requiredKeypoints: [KEYPOINT.NOSE, KEYPOINT.LEFT_EAR, KEYPOINT.RIGHT_EAR, KEYPOINT.LEFT_SHOULDER, KEYPOINT.RIGHT_SHOULDER],
  },
  standing: {
    name: 'Standing Posture',
    emoji: '🧍',
    description: 'Stand tall with feet hip-width apart. Align ears, shoulders, hips, and ankles.',
    tips: [
      'Weight evenly distributed',
      'Shoulders relaxed and back',
      'Chin slightly tucked',
      'Engage your core'
    ],
    requiredKeypoints: [KEYPOINT.NOSE, KEYPOINT.LEFT_SHOULDER, KEYPOINT.RIGHT_SHOULDER, KEYPOINT.LEFT_HIP, KEYPOINT.RIGHT_HIP],
  }
};

export class ExerciseGuide {
  constructor() {
    this.currentExercise = null;
    this.reps = 0;
    this.formScores = [];
    this.startTime = null;
    this.phase = 'idle'; // 'idle', 'up', 'down'
    this.lastFeedback = '';
    this.angleHistory = [];
    this.repThreshold = { down: 90, up: 160 }; // For squats
  }

  /**
   * Get available exercises
   */
  getExercises() {
    return EXERCISES;
  }

  /**
   * Start an exercise session
   */
  startExercise(exerciseId) {
    if (!EXERCISES[exerciseId]) return false;
    this.currentExercise = exerciseId;
    this.reps = 0;
    this.formScores = [];
    this.startTime = Date.now();
    this.phase = 'idle';
    this.lastFeedback = EXERCISES[exerciseId].description;
    this.angleHistory = [];
    return true;
  }

  /**
   * Stop current exercise
   */
  stopExercise() {
    const summary = this.getSummary();
    this.currentExercise = null;
    this.reps = 0;
    this.formScores = [];
    this.startTime = null;
    this.phase = 'idle';
    return summary;
  }

  /**
   * Analyze a frame for the current exercise
   */
  analyzeFrame(keypoints) {
    if (!this.currentExercise || !keypoints) return null;

    switch (this.currentExercise) {
      case 'squat':
        return this.analyzeSquat(keypoints);
      case 'shoulder-raise':
        return this.analyzeShoulderRaise(keypoints);
      case 'neck-stretch':
        return this.analyzeNeckStretch(keypoints);
      case 'standing':
        return this.analyzeStandingPosture(keypoints);
      default:
        return null;
    }
  }

  /**
   * Analyze squat form
   */
  analyzeSquat(kps) {
    const lh = kps[KEYPOINT.LEFT_HIP];
    const rh = kps[KEYPOINT.RIGHT_HIP];
    const lk = kps[KEYPOINT.LEFT_KNEE];
    const rk = kps[KEYPOINT.RIGHT_KNEE];
    const la = kps[KEYPOINT.LEFT_ANKLE];
    const ra = kps[KEYPOINT.RIGHT_ANKLE];

    if (!this.hasRequiredKeypoints(kps, 'squat')) {
      return { feedback: 'Position your full body in frame', formScore: null };
    }

    // Calculate knee angle (hip-knee-ankle)
    const leftKneeAngle = this.angleBetween(lh, lk, la);
    const rightKneeAngle = this.angleBetween(rh, rk, ra);
    const avgKneeAngle = (leftKneeAngle + rightKneeAngle) / 2;

    this.angleHistory.push(avgKneeAngle);
    if (this.angleHistory.length > 30) this.angleHistory.shift();

    // Rep counting via phase detection
    if (this.phase === 'idle' || this.phase === 'up') {
      if (avgKneeAngle < this.repThreshold.down) {
        this.phase = 'down';
      }
    } else if (this.phase === 'down') {
      if (avgKneeAngle > this.repThreshold.up) {
        this.phase = 'up';
        this.reps++;
        // Score this rep
        const lowestAngle = Math.min(...this.angleHistory.slice(-15));
        const formScore = this.scoreSquatForm(lowestAngle, kps);
        this.formScores.push(formScore);
      }
    }

    // Generate feedback
    let feedback = '';
    let formScore = 0;

    // Check knee-over-toe
    if (lk && la && lk.x < la.x - 20) {
      feedback = '⚠️ Knees too far forward — push hips back';
      formScore = Math.max(formScore, 30);
    }

    // Check back straightness
    const ls = kps[KEYPOINT.LEFT_SHOULDER];
    const rs = kps[KEYPOINT.RIGHT_SHOULDER];
    if (ls && rs && lh && rh) {
      const shoulderMid = { x: (ls.x + rs.x) / 2, y: (ls.y + rs.y) / 2 };
      const hipMid = { x: (lh.x + rh.x) / 2, y: (lh.y + rh.y) / 2 };
      const backLean = Math.abs(shoulderMid.x - hipMid.x) / Math.abs(shoulderMid.y - hipMid.y);
      if (backLean > 0.4) {
        feedback = '⚠️ Keep your back more upright';
        formScore = Math.max(formScore, 40);
      }
    }

    if (!feedback) {
      if (avgKneeAngle > 150) {
        feedback = '⬇️ Bend your knees to begin the squat';
        formScore = 70;
      } else if (avgKneeAngle > 110) {
        feedback = '⬇️ Go deeper — aim for parallel';
        formScore = 75;
      } else {
        feedback = '✅ Good form! Push through your heels to stand';
        formScore = 95;
      }
    }

    this.lastFeedback = feedback;

    return {
      feedback,
      formScore,
      reps: this.reps,
      angle: Math.round(avgKneeAngle),
      phase: this.phase
    };
  }

  /**
   * Analyze shoulder raise form
   */
  analyzeShoulderRaise(kps) {
    const ls = kps[KEYPOINT.LEFT_SHOULDER];
    const rs = kps[KEYPOINT.RIGHT_SHOULDER];
    const lw = kps[KEYPOINT.LEFT_WRIST];
    const rw = kps[KEYPOINT.RIGHT_WRIST];
    const le = kps[KEYPOINT.LEFT_ELBOW];
    const re = kps[KEYPOINT.RIGHT_ELBOW];

    if (!this.hasRequiredKeypoints(kps, 'shoulder-raise')) {
      return { feedback: 'Show your full upper body', formScore: null };
    }

    // Calculate arm elevation angle
    const leftArmAngle = this.angleBetween(
      { x: ls.x, y: ls.y - 100 }, // point straight up
      ls,
      lw
    );
    const rightArmAngle = this.angleBetween(
      { x: rs.x, y: rs.y - 100 },
      rs,
      rw
    );
    const avgArmAngle = (leftArmAngle + rightArmAngle) / 2;

    this.angleHistory.push(avgArmAngle);
    if (this.angleHistory.length > 30) this.angleHistory.shift();

    // Rep counting
    if (this.phase === 'idle' || this.phase === 'down') {
      if (avgArmAngle < 45) { // Arms raised near horizontal
        this.phase = 'up';
      }
    } else if (this.phase === 'up') {
      if (avgArmAngle > 120) { // Arms back down
        this.phase = 'down';
        this.reps++;
        this.formScores.push(Math.min(avgArmAngle, 100));
      }
    }

    let feedback = '';
    if (avgArmAngle > 120) {
      feedback = '⬆️ Raise your arms to shoulder height';
    } else if (avgArmAngle > 60) {
      feedback = '⬆️ Keep raising — almost there';
    } else if (avgArmAngle >= 30) {
      feedback = '✅ Perfect height! Hold briefly, then lower slowly';
    } else {
      feedback = '⬇️ Don\'t raise above shoulder height';
    }

    // Check symmetry
    const armDiff = Math.abs(leftArmAngle - rightArmAngle);
    if (armDiff > 20) {
      feedback = '⚠️ Keep both arms at the same height';
    }

    this.lastFeedback = feedback;
    return {
      feedback,
      formScore: Math.max(0, 100 - Math.abs(avgArmAngle - 60)),
      reps: this.reps,
      angle: Math.round(avgArmAngle),
      phase: this.phase
    };
  }

  /**
   * Analyze neck stretch
   */
  analyzeNeckStretch(kps) {
    const nose = kps[KEYPOINT.NOSE];
    const le = kps[KEYPOINT.LEFT_EAR];
    const re = kps[KEYPOINT.RIGHT_EAR];
    const ls = kps[KEYPOINT.LEFT_SHOULDER];
    const rs = kps[KEYPOINT.RIGHT_SHOULDER];

    if (!this.hasRequiredKeypoints(kps, 'neck-stretch')) {
      return { feedback: 'Show your head and shoulders', formScore: null };
    }

    // Calculate head tilt
    const midShoulderX = (ls.x + rs.x) / 2;
    const midShoulderY = (ls.y + rs.y) / 2;
    const headTilt = Math.atan2(nose.x - midShoulderX, midShoulderY - nose.y) * (180 / Math.PI);

    let feedback = '';
    let formScore = 80;

    if (Math.abs(headTilt) < 5) {
      feedback = '↔️ Tilt your head gently to one side';
      formScore = 60;
    } else if (Math.abs(headTilt) < 15) {
      feedback = '✅ Good stretch — hold for 15 seconds';
      formScore = 95;
    } else if (Math.abs(headTilt) < 30) {
      feedback = '✅ Nice deep stretch — breathe and hold';
      formScore = 90;
    } else {
      feedback = '⚠️ Don\'t over-tilt — reduce the angle slightly';
      formScore = 60;
    }

    // Check shoulders aren't raising
    const shoulderTilt = Math.abs(ls.y - rs.y);
    if (shoulderTilt > 30) {
      feedback = '⚠️ Keep your shoulders level and relaxed';
      formScore = 50;
    }

    this.lastFeedback = feedback;
    return {
      feedback,
      formScore,
      reps: this.reps,
      angle: Math.round(headTilt),
      phase: 'hold'
    };
  }

  /**
   * Analyze standing posture
   */
  analyzeStandingPosture(kps) {
    const nose = kps[KEYPOINT.NOSE];
    const ls = kps[KEYPOINT.LEFT_SHOULDER];
    const rs = kps[KEYPOINT.RIGHT_SHOULDER];
    const lh = kps[KEYPOINT.LEFT_HIP];
    const rh = kps[KEYPOINT.RIGHT_HIP];

    if (!this.hasRequiredKeypoints(kps, 'standing')) {
      return { feedback: 'Stand in full view of the camera', formScore: null };
    }

    let feedback = '';
    let formScore = 100;
    const issues = [];

    // Check shoulder alignment
    const shoulderTilt = Math.abs(ls.y - rs.y);
    if (shoulderTilt > 15) {
      issues.push('Level your shoulders');
      formScore -= 20;
    }

    // Check hip alignment
    const hipTilt = Math.abs(lh.y - rh.y);
    if (hipTilt > 15) {
      issues.push('Level your hips');
      formScore -= 15;
    }

    // Check vertical alignment (ear-shoulder-hip)
    const midShoulder = { x: (ls.x + rs.x) / 2, y: (ls.y + rs.y) / 2 };
    const midHip = { x: (lh.x + rh.x) / 2, y: (lh.y + rh.y) / 2 };
    const alignment = Math.abs(midShoulder.x - midHip.x);
    if (alignment > 20) {
      issues.push('Align shoulders over hips');
      formScore -= 20;
    }

    // Check head position
    const headForward = Math.abs(nose.x - midShoulder.x);
    if (headForward > 25) {
      issues.push('Tuck your chin — head forward');
      formScore -= 15;
    }

    if (issues.length === 0) {
      feedback = '✅ Excellent standing posture!';
    } else {
      feedback = '⚠️ ' + issues.join(' · ');
    }

    this.lastFeedback = feedback;
    return { feedback, formScore: Math.max(0, formScore), reps: 0, angle: 0, phase: 'hold' };
  }

  /**
   * Score squat form quality
   */
  scoreSquatForm(lowestAngle, kps) {
    let score = 100;
    // Depth score — lower is better (up to a point)
    if (lowestAngle > 110) score -= 20; // Not deep enough
    if (lowestAngle > 130) score -= 20; // Very shallow
    if (lowestAngle < 60) score -= 10;  // Too deep
    return Math.max(0, Math.min(100, score));
  }

  /**
   * Calculate angle at point B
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
   * Check if required keypoints are visible
   */
  hasRequiredKeypoints(kps, exerciseId) {
    const exercise = EXERCISES[exerciseId];
    if (!exercise) return false;
    return exercise.requiredKeypoints.every(idx =>
      kps[idx] && kps[idx].score > 0.25
    );
  }

  /**
   * Get elapsed time string
   */
  getElapsedTime() {
    if (!this.startTime) return '0:00';
    const elapsed = Math.floor((Date.now() - this.startTime) / 1000);
    const mins = Math.floor(elapsed / 60);
    const secs = elapsed % 60;
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  }

  /**
   * Get session summary
   */
  getSummary() {
    return {
      exercise: this.currentExercise,
      reps: this.reps,
      avgFormScore: this.formScores.length > 0
        ? Math.round(this.formScores.reduce((a, b) => a + b, 0) / this.formScores.length)
        : null,
      duration: this.getElapsedTime()
    };
  }
}
