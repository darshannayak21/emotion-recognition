"""
MediaPipe FaceMesh Wrappers for CPU-optimized landmark extraction.
"""
import cv2
import mediapipe as mp
import numpy as np
import src.config as cfg

class FaceDetector:
    def __init__(self):
        """
        Initializes the MediaPipe Face Mesh detector.
        """
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=cfg.FaceMeshConfig.MAX_FACES,
            refine_landmarks=cfg.FaceMeshConfig.REFINE_LANDMARKS,
            min_detection_confidence=cfg.FaceMeshConfig.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=cfg.FaceMeshConfig.MIN_TRACKING_CONFIDENCE
        )

    def process(self, frame_bgr: np.ndarray):
        """
        Processes a BGR frame and returns landmarks.
        
        Args:
            frame_bgr: The BGR image frame from OpenCV.
            
        Returns:
            face_landmarks: A list of landmarks if found, else None.
            frame_rgb: The converted RGB frame (useful for downstream).
        """
        # Convert the BGR image to RGB before processing
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        
        # To improve performance, optionally mark the image as not writeable
        frame_rgb.flags.writeable = False
        results = self.face_mesh.process(frame_rgb)
        
        face_landmarks = None
        if results.multi_face_landmarks:
            # We assume MAX_FACES = 1 for the focused patient
            face_landmarks = results.multi_face_landmarks[0]
            
        return face_landmarks, frame_rgb

    def extract_dict(self, face_landmarks, width_pixels, height_pixels):
        """
        Convert normalized landmarks to a dictionary array of pixel coordinates.
        This provides a standardized, easy-to-use structure.
        """
        if not face_landmarks:
            return None
            
        landmarks = []
        for lm in face_landmarks.landmark:
            # Convert normalized coords [0.0, 1.0] to pixel values
            x = int(lm.x * width_pixels)
            y = int(lm.y * height_pixels)
            landmarks.append((x, y))
            
        return landmarks
        
    def release(self):
        self.face_mesh.close()
