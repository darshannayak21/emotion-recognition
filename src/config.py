"""
Configuration settings for the Pain and Distress Detection Pipeline.
"""
import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Emotion Model URL (a lightweight ONNX model for FER - example path)
# We use a reliable ONNX Emotion model trained on FER2013/AffectNet for CPU speed
EMOTION_MODEL_FILENAME = "emotion_ferplus.onnx"
# EMOTION_MODEL_URL = "https://github.com/onnx/models/raw/main/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
# Source: ONNX Model Zoo FERPlus
EMOTION_MODEL_URL = "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"

# Video Settings
TARGET_FPS = 30           # Lock FPS to prevent overwhelming CPU
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

# Feature Extractors Configuration
class FaceMeshConfig:
    MAX_FACES = 1
    REFINE_LANDMARKS = True
    MIN_DETECTION_CONFIDENCE = 0.6
    MIN_TRACKING_CONFIDENCE = 0.6

# Heuristics Thresholds
class PainCryConfig:
    # Eye Aspect Ratio thresholds for crying/squinting (increase to detect lighter squints)
    EAR_CLOSED_THRESHOLD = 0.25 
    
    # Mouth Aspect Ratio thresholds for sobbing/screaming (decrease to detect smaller mouth openings)
    MAR_SOB_THRESHOLD = 0.50
    
    # Brow Contraction distance threshold (normalized) (increase to trigger earlier)
    BROW_CONTRACTION_THRESHOLD = 0.055
    
    # Time constants (in frames, assuming 30 FPS)
    # Reduced from 3 seconds to 1.5 seconds for much faster feedback
    CRY_PERSISTENCE_FRAMES = 45  
    SMOOTHING_WINDOW = 10        # Moving average window (faster response)

# Distress Weights Calculation (adds to 1.0)
class DistressWeights:
    # Increased weights for negative emotions so distress triggers easier
    EMOTION_SADNESS = 0.45
    EMOTION_FEAR = 0.20
    EMOTION_DISGUST = 0.15
    PAIN_BROW_CONTRACTION = 0.35
    CRY_MOUTH_SOB = 0.20
    CRY_EYES_CLOSED = 0.15
