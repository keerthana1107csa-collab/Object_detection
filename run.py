"""One-click runner: installs the packages, then runs the demo.
No terminal needed. Just open this file and press Run."""
import subprocess
import sys

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "opencv-python", "numpy", "scipy"])

sys.argv = ["main.py", "--source", "demo", "--no-show"]
import main

main.main()
