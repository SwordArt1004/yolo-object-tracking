
import subprocess
import os
import sys

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "streamlit", "run", os.path.abspath("app.py")])