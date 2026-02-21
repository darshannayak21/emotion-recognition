"""
Threaded Camera Capture for non-blocking I/O.
Prevents the processing pipeline from causing frame lag.
"""
import cv2
import threading
import time
import src.config as cfg

class ThreadedCamera:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        
        # Configure Camera properties
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.DISPLAY_WIDTH)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.DISPLAY_HEIGHT)
        self.stream.set(cv2.CAP_PROP_FPS, cfg.TARGET_FPS)
        
        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False
        self.lock = threading.Lock()

    def start(self):
        """Starts the background thread."""
        t = threading.Thread(target=self.update, args=())
        t.daemon = True
        t.start()
        return self

    def update(self):
        """Continuously grab frames from the stream."""
        while True:
            if self.stopped:
                return
            
            grabbed, frame = self.stream.read()
            with self.lock:
                self.grabbed = grabbed
                self.frame = frame

    def read(self):
        """Return the most recently read frame."""
        with self.lock:
            if self.frame is not None:
                return self.frame.copy()
            return None

    def stop(self):
        """Stop reading frames."""
        self.stopped = True
        self.stream.release()
