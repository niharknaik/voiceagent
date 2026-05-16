"""
pytest conftest — fixes ModuleNotFoundError: No module named 'app' (Bug #15).
Inserts the project root into sys.path so all tests can import app modules.
"""
import sys
from pathlib import Path

# Insert project root (voiceagent/) into sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
