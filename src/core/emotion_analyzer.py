"""
Pretrained Emotion Analysis using ONNX Runtime.
Optimized for CPU inference.

Model used: emotion_ferplus (8 emotions)
Emotions: neutral, happiness, surprise, sadness, anger, disgust, fear, contempt
"""
import os
import cv2
import numpy as np
import onnxruntime as ort
from scipy.special import softmax
import src.config as cfg

class EmotionAnalyzer:
    def __init__(self):
        """
        Loads the ONNX Runtime session for Emotion Recognition.
        """
        self.model_path = os.path.join(cfg.MODELS_DIR, cfg.EMOTION_MODEL_FILENAME)
        if not os.path.exists(self.model_path):
            from src.utils.model_downloader import download_file
            # If model is missing, trigger download synchronously
            print("[INFO] Emotion Model missing. Downloading...")
            download_file(cfg.EMOTION_MODEL_URL, self.model_path)
        
        # CPU-only provider for broad compatibility and safe real-time performance
        providers = ['CPUExecutionProvider']
        self.session = ort.InferenceSession(self.model_path, providers=providers)
        
        # Ensure we bind to correct inputs
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        
        # FERPlus default labels
        self.emotion_labels = [
            "Neutral", "Happiness", "Surprise", "Sadness", 
            "Anger", "Disgust", "Fear", "Contempt"
        ]

    def _preprocess(self, face_bgr):
        """
        Preprocess the bounding box ROI into 64x64 grayscale float image
        """
        # Convert to grayscale
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        
        # The ONNX model usually expects 64x64 shape for FERPlus
        # Note: if shape[2] is a dimension, check standard ONNX models
        target_size = (64, 64) 
        
        # Resize
        resized = cv2.resize(gray, target_size)
        
        # Reshape to N x C x H x W i.e. 1 x 1 x 64 x 64
        img_data = resized.astype(np.float32)
        
        # Often needs to be expanded
        img_data = np.expand_dims(img_data, axis=0)
        img_data = np.expand_dims(img_data, axis=0)
        return img_data

    def predict(self, face_bgr):
        """
        Runs emotion inference.
        
        Args:
            face_bgr: Bounding box crop of the face from the original frame.
            
        Returns:
            dict mapping 'Emotion' to 'Probability' (0.0 - 1.0)
        """
        if face_bgr is None or face_bgr.size == 0:
            return None

        # Preprocess
        input_data = self._preprocess(face_bgr)
        
        # Inference
        raw_scores = self.session.run([self.output_name], {self.input_name: input_data})[0]
        
        # Softmax to get probabilities (since raw output are logits usually)
        probabilities = softmax(raw_scores[0])
        
        # Build dictionary map
        result = {}
        for idx, label in enumerate(self.emotion_labels):
            result[label] = float(probabilities[idx])
            
        return result
