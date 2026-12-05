import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("REFLEX_LOG_DIR", "/tmp/reflex-test-logs")
