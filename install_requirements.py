import os
import subprocess
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
print("\nDone. You can close this terminal.")