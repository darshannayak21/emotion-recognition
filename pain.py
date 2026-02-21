# Forward to main.py
import subprocess
import sys

if __name__ == "__main__":
    print("[INFO] Redirecting to main.py...")
    subprocess.call([sys.executable, "main.py"])