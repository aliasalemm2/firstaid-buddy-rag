import os
import subprocess
import sys
import threading
import webbrowser

os.chdir(os.path.dirname(os.path.abspath(__file__)))
threading.Timer(15, lambda: webbrowser.open("http://localhost:8501")).start()
subprocess.run([
    sys.executable, "-m", "streamlit", "run", "app.py",
    "--server.headless=true",
])