"""
Entry point for the Pain and Distress Detection System.
"""
import sys
import cv2
import time
from src.pipeline import PainDistressPipeline
from src.core.camera import ThreadedCamera
from src.utils.model_downloader import ensure_models_exist
import src.config as cfg

def main():
    print("==================================================")
    print("   AI PAIN & DISTRESS DETECTION SYSTEM (CPU)   ")
    print("==================================================")
    
    # Ensure models are downloaded first
    ensure_models_exist()
    
    # Initialize Pipeline
    pipeline = PainDistressPipeline()
    
    # Initialize Camera
    print("[INFO] Starting Camera Thread...")
    cam = ThreadedCamera(src=0).start()
    time.sleep(2.0) # Allow camera sensor to warm up
    
    print("[INFO] Processing Started. Press 'q' to quit.")
    
    # Try locking to target FPS to save CPU
    frame_time = 1.0 / cfg.TARGET_FPS
    
    try:
        while True:
            start_t = time.time()
            
            frame = cam.read()
            if frame is None:
                continue

            # Run Full Pipeline
            output_frame = pipeline.process_frame(frame)
            
            # FPS Calculation for Display
            fps = 1.0 / (time.time() - start_t + 1e-6)
            cv2.putText(output_frame, f"FPS: {fps:.1f}", (cfg.DISPLAY_WIDTH - 150, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow("Production Pain & Distress Monitor", output_frame)
            
            # FPS Limiter & Exit Key
            elapsed = time.time() - start_t
            sleep_time = max(0, frame_time - elapsed)
            time.sleep(sleep_time)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
                
    except KeyboardInterrupt:
        print("[INFO] Interrupted by user.")
    finally:
        print("[INFO] Shutting down...")
        cam.stop()
        cv2.destroyAllWindows()
        pipeline.face_detector.release()
        print("[INFO] Cleanup complete.")

if __name__ == "__main__":
    main()
