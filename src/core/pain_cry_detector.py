"""
Extracts geometric heuristics (Action Units) from MediaPipe Landmarks
to calculate indicators of facial pain, distress, and crying.
"""
import math
import numpy as np
import src.config as cfg

class PainCryDetector:
    def __init__(self):
        # MediaPipe Landmark Indices (Approximations matching standard FaceMesh)
        # Left Eye (clockwise from outer)
        self.LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
        # Right Eye (clockwise from inner)
        self.RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
        
        # Inner Brows
        self.LEFT_INNER_BROW = 107
        self.RIGHT_INNER_BROW = 336
        
        # Mouth Inner
        self.MOUTH_INNER_LEFT = 78
        self.MOUTH_INNER_RIGHT = 308
        self.MOUTH_INNER_TOP = 13
        self.MOUTH_INNER_BOTTOM = 14
        
        # Reference (for distance normalization)
        self.NOSE_BRIDGE = 168
        self.CHIN = 152

    def calculate_distance(self, pt1, pt2):
        """Euclidean distance between two pixel coordinates (x,y)."""
        return math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])

    def get_ear(self, eye_pts, landmarks):
        """
        Calculate Eye Aspect Ratio (EAR)
        EAR = ( ||P2 - P6|| + ||P3 - P5|| ) / ( 2 * ||P1 - P4|| )
        """
        p1 = landmarks[eye_pts[0]]
        p2 = landmarks[eye_pts[1]]
        p3 = landmarks[eye_pts[2]]
        p4 = landmarks[eye_pts[3]]
        p5 = landmarks[eye_pts[4]]
        p6 = landmarks[eye_pts[5]]

        v1 = self.calculate_distance(p2, p6)
        v2 = self.calculate_distance(p3, p5)
        h1 = self.calculate_distance(p1, p4)

        # Protect against div by zero
        if h1 == 0:
            return 0.0
            
        return (v1 + v2) / (2.0 * h1)

    def get_mar(self, landmarks):
        """
        Calculate Mouth Aspect Ratio (MAR) to detect sobbing or screaming.
        MAR = Vertical_Mouth_Dist / Horizontal_Mouth_Dist
        """
        p_left = landmarks[self.MOUTH_INNER_LEFT]
        p_right = landmarks[self.MOUTH_INNER_RIGHT]
        p_top = landmarks[self.MOUTH_INNER_TOP]
        p_bottom = landmarks[self.MOUTH_INNER_BOTTOM]

        v1 = self.calculate_distance(p_top, p_bottom)
        h1 = self.calculate_distance(p_left, p_right)

        if h1 == 0: return 0.0
        return v1 / h1
        
    def get_brow_contraction(self, landmarks):
        """
        Calculate brow contraction, an indicator of pain (Corrugator supercilii muscle AU4).
        Normalized by the face height (nose bridge to chin).
        """
        left_brow = landmarks[self.LEFT_INNER_BROW]
        right_brow = landmarks[self.RIGHT_INNER_BROW]
        
        nose = landmarks[self.NOSE_BRIDGE]
        chin = landmarks[self.CHIN]
        
        brow_dist = self.calculate_distance(left_brow, right_brow)
        face_height = self.calculate_distance(nose, chin)
        
        if face_height == 0: return 0.0
        return brow_dist / face_height

    def extract_features(self, landmarks_dict):
        """
        Consumes the raw landmark dict (pixel coordinates) and returns feature vectors.
        """
        if not landmarks_dict:
            return None

        left_ear = self.get_ear(self.LEFT_EYE_INDICES, landmarks_dict)
        right_ear = self.get_ear(self.RIGHT_EYE_INDICES, landmarks_dict)
        avg_ear = (left_ear + right_ear) / 2.0
        
        mar = self.get_mar(landmarks_dict)
        
        brow_contraction = self.get_brow_contraction(landmarks_dict)

        # Baseline checks vs configured thresholds
        eyes_closed = avg_ear < cfg.PainCryConfig.EAR_CLOSED_THRESHOLD
        mouth_stretching = mar > cfg.PainCryConfig.MAR_SOB_THRESHOLD
        
        # When distressed/in pain, brow contraction distance decreases.
        # We model "high pain contraction" as the distance being VERY small.
        # i.e., distance < threshold = contracted
        brows_contracted = brow_contraction < cfg.PainCryConfig.BROW_CONTRACTION_THRESHOLD

        return {
            "avg_ear": avg_ear,
            "mar": mar,
            "brow_dist_norm": brow_contraction,
            "eyes_closed": eyes_closed,
            "mouth_stretching": mouth_stretching,
            "brows_contracted": brows_contracted
        }
