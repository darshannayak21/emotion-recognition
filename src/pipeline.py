"""
Main Orchestration Pipeline.
Connects camera frame to face detection, cropping, heuristics, and emotion models.
"""
import cv2
import numpy as np
from src.core.face_detector import FaceDetector
from src.core.emotion_analyzer import EmotionAnalyzer
from src.core.pain_cry_detector import PainCryDetector
from src.utils.smoothing import ScoreManager
from src.utils.visualization import Visualizer

class PainDistressPipeline:
    def __init__(self):
        print("[INFO] Initializing Pipeline Modules...")
        self.face_detector = FaceDetector()
        self.emotion_analyzer = EmotionAnalyzer()
        self.pain_detector = PainCryDetector()
        self.score_manager = ScoreManager()
        self.visualizer = Visualizer()
        print("[INFO] Pipeline Ready.")

    def _get_expanded_bbox(self, landmarks, frame_w, frame_h, expansion=0.2):
        """Computes a bounding box of the face with margin for emotion model."""
        xs = [pt[0] for pt in landmarks]
        ys = [pt[1] for pt in landmarks]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        
        w = x_max - x_min
        h = y_max - y_min
        
        x_min = max(0, int(x_min - w * expansion))
        y_min = max(0, int(y_min - h * expansion))
        x_max = min(frame_w, int(x_max + w * expansion))
        y_max = min(frame_h, int(y_max + h * expansion))
        return (x_min, y_min, x_max, y_max)

    def process_frame(self, frame_bgr):
        """Run the full AI pipeline on a single frame."""
        h, w = frame_bgr.shape[:2]
        
        # 1. Landmarks
        landmarks_norm, frame_rgb = self.face_detector.process(frame_bgr)
        landmarks = self.face_detector.extract_dict(landmarks_norm, w, h)
        
        if not landmarks:
            # Still update smoothing with zeros
            self.score_manager.update({}, {})
            return self.visualizer.draw_hud(frame_bgr, None)

        # 2. Extract Geometric Features (Pain / Crying)
        geom_features = self.pain_detector.extract_features(landmarks)
        
        # 3. Extract Face ROI & Run Emotion Classifier
        x_min, y_min, x_max, y_max = self._get_expanded_bbox(landmarks, w, h)
        face_roi = frame_bgr[y_min:y_max, x_min:x_max]
        
        emotion_probs = self.emotion_analyzer.predict(face_roi)

        # 4. Integrate & Smooth Scores
        scores = self.score_manager.update(emotion_probs, geom_features)
        
        # 5. Build Result dict for UI
        results = {
            "features": geom_features,
            "emotion_probs": emotion_probs,
            "scores": scores
        }
        
        # Draw Mesh faintly
        for pt in landmarks:
            cv2.circle(frame_bgr, pt, 1, (0, 255, 0), -1)

        # 6. Overlay HUD
        frame_with_hud = self.visualizer.draw_hud(frame_bgr, results)
        return frame_with_hud
