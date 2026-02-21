"""
HUD and Visualization utilities using OpenCV.
Produces production-grade overlays for severity metrics.
"""
import cv2
import numpy as np

class Visualizer:
    def __init__(self):
        # Color palette
        self.COLOR_BG = (30, 30, 30)
        self.COLOR_TEXT = (255, 255, 255)
        self.COLOR_ACCENT = (0, 215, 255)
        self.COLOR_DANGER = (0, 0, 255)       # Red for critical distress
        self.COLOR_WARNING = (0, 165, 255)    # Orange 
        self.COLOR_SAFE = (0, 255, 0)         # Green

    def get_severity_color(self, score):
        if score > 75: return self.COLOR_DANGER
        if score > 40: return self.COLOR_WARNING
        return self.COLOR_SAFE

    def draw_hud(self, frame, results):
        """
        Draws the main interface.
        Results is a dict containing:
        - emotion_probs
        - features (dict: avg_ear, mar, etc)
        - scores (dict: pain_score, distress_score, crying_detected)
        """
        h, w = frame.shape[:2]
        
        # Transparent overlay panel
        overlay = frame.copy()
        panel_w = 320
        cv2.rectangle(overlay, (0, 0), (panel_w, h), self.COLOR_BG, -1)
        
        # Apply alpha
        alpha = 0.6
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        if not results or not results.get("scores"):
            cv2.putText(frame, "No Face Detected", (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLOR_WARNING, 2)
            return frame

        scores = results["scores"]
        pain = scores["pain_score"]
        distress = scores["distress_score"]
        crying = scores["crying_detected"]
        
        top_offset = 40
        line_height = 40
        
        # 1. Distress Score (Main Metric)
        color_distress = self.get_severity_color(distress)
        cv2.putText(frame, "DISTRESS SYSTEM", (20, top_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.COLOR_TEXT, 2)
        top_offset += line_height
        
        cv2.putText(frame, f"Distress: {distress:.1f}/100", (20, top_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color_distress, 2)
        top_offset += line_height

        # 2. Pain Score
        color_pain = self.get_severity_color(pain)
        cv2.putText(frame, f"Pain Index: {pain:.1f}", (20, top_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_pain, 2)
        top_offset += line_height

        # 3. Crying Indicator
        cry_text = "YES" if crying else "NO"
        cry_color = self.COLOR_DANGER if crying else self.COLOR_SAFE
        cv2.putText(frame, f"Crying Detected: {cry_text}", (20, top_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, cry_color, 2)
        top_offset += line_height * 2

        # 4. Top Emotion
        emotions = results.get("emotion_probs")
        if emotions:
            best_emotion = max(emotions, key=emotions.get)
            best_conf = emotions[best_emotion] * 100
            cv2.putText(frame, f"Top Emotion: {best_emotion}", (20, top_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLOR_ACCENT, 1)
            top_offset += int(line_height * 0.8)
            cv2.putText(frame, f"Confidence: {best_conf:.1f}%", (20, top_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLOR_TEXT, 1)
            top_offset += line_height

        # 5. Geometrics Log
        features = results.get("features")
        if features:
            cv2.putText(frame, f"Eyes Clsd: {features['eyes_closed']}", (20, top_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_TEXT, 1)
            top_offset += int(line_height * 0.6)
            cv2.putText(frame, f"Mouth Sob: {features['mouth_stretching']}", (20, top_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_TEXT, 1)
            top_offset += int(line_height * 0.6)
            cv2.putText(frame, f"Brows Contract: {features['brows_contracted']}", (20, top_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_TEXT, 1)

        return frame
