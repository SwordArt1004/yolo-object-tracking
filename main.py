# import subprocess
# import os
#
# if __name__ == "__main__":
#     subprocess.run(["python", "-m", "streamlit", "run", os.path.abspath("app.py")])

import subprocess
import os
import sys

if __name__ == "__main__":
    # Sử dụng sys.executable thay vì viết cứng chữ "python"
    subprocess.run([sys.executable, "-m", "streamlit", "run", os.path.abspath("app.py")])