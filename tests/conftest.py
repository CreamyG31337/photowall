import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))           # synthetic.py
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))  # photowall without installing
