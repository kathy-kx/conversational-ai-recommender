import os
import sys

# Add project root to sys.path so `app.*` imports resolve when running pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
