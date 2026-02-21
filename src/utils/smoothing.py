"""
Temporal smoothing and aggregated score logic.
Maintains a sliding window of recent frames to prevent GUI flickering
and to establish temporal persistence (e.g., crying requires 3s of sadness/closed eyes).
"""
import collections
import src.config as cfg

class ScoreManager:
    def __init__(self):
        """
        Initializes metric trackers.
        """
        # Deques for rolling averages
        self.history_distress = collections.deque(maxlen=cfg.PainCryConfig.SMOOTHING_WINDOW)
        self.history_pain = collections.deque(maxlen=cfg.PainCryConfig.SMOOTHING_WINDOW)
        
        # Tracking true/false persistence for crying
        # Crying should be sticky; crying doesn't turn off instantaneously
        self.cry_persistence_queue = collections.deque(maxlen=cfg.PainCryConfig.CRY_PERSISTENCE_FRAMES)
        
    def _calculate_base_pain_score(self, emotion_probs, geometric_features):
        """
        Calculates an instantaneous pain score based on weighted factors.
        """
        score = 0.0
        
        # Add emotion vectors 
        if emotion_probs:
            # Negative emotions contribute to pain/distress
            score += emotion_probs.get("Sadness", 0) * cfg.DistressWeights.EMOTION_SADNESS
            score += emotion_probs.get("Fear", 0) * cfg.DistressWeights.EMOTION_FEAR
            score += emotion_probs.get("Disgust", 0) * cfg.DistressWeights.EMOTION_DISGUST

        # Add geometric heuristics
        if geometric_features:
            # Full weighted contraction penalty.
            # If threshold is 0.045, and current is 0.030, diff = 0.015. 
            # We map this gracefully. If smaller than threshold, it adds points.
            dist = geometric_features["brow_dist_norm"]
            thresh_b = cfg.PainCryConfig.BROW_CONTRACTION_THRESHOLD
            if dist < thresh_b:
                # 0 at threshold, 1.0 at 0 dist
                intensity = min(1.0, (thresh_b - dist) / thresh_b)
                score += intensity * cfg.DistressWeights.PAIN_BROW_CONTRACTION  

            
            # Mouth sobbing
            if geometric_features["mouth_stretching"]:
                # High stretching = 1.0 penalty
                score += cfg.DistressWeights.CRY_MOUTH_SOB
                
            # Eyes closed/squinting in pain
            if geometric_features["eyes_closed"]:
                score += cfg.DistressWeights.CRY_EYES_CLOSED
                
        # Scale to 0 - 100
        return min(100.0, score * 100.0)

    def update(self, emotion_probs, geometric_features):
        """
        Pushes a new frame's data and returns the smoothed, finalized scores.
        """
        # 1. Calculate Instantaneous Pain Score
        instant_pain = self._calculate_base_pain_score(emotion_probs, geometric_features)
        
        # 2. Heuristic Crying Check
        # Crying: High sadness AND (Eyes squints/closed OR Mouth Sobbing)
        is_crying_now = False
        if emotion_probs and geometric_features:
            # Neural Net 'Sadness' probability lowered to 25% to trigger easier
            is_sad = emotion_probs.get("Sadness", 0) > 0.25
            is_afraid = emotion_probs.get("Fear", 0) > 0.30
            
            # If strongly sad OR (moderately sad and showing physical crying geometry)
            is_crying_now = (is_sad and (geometric_features["eyes_closed"] or geometric_features["mouth_stretching"])) or (emotion_probs.get("Sadness", 0) > 0.60)

        self.cry_persistence_queue.append(1 if is_crying_now else 0)
        
        # Evaluate temporal crying (e.g. at least X% of the last N frames were 'crying')
        # We use a 30% hit rate within the last 3 seconds to confirm a "crying state"
        cry_sum = sum(self.cry_persistence_queue)
        crying_detected = cry_sum > (0.30 * cfg.PainCryConfig.CRY_PERSISTENCE_FRAMES)
        
        # 3. Calculate Distress component
        # Distress is elevated further if currently in a crying 'state'
        base_distress = instant_pain 
        if crying_detected:
            # Bump distress dramatically if crying state is locked in
            base_distress = max(base_distress, 60.0) + 15.0  

        # 4. Smooth out scores
        self.history_pain.append(instant_pain)
        self.history_distress.append(base_distress)

        smoothed_pain = sum(self.history_pain) / len(self.history_pain)
        smoothed_distress = sum(self.history_distress) / len(self.history_distress)
        
        # Cap to 100 max
        smoothed_distress = min(100.0, smoothed_distress)
        
        return {
            "pain_score": smoothed_pain,
            "distress_score": smoothed_distress,
            "crying_detected": crying_detected
        }
