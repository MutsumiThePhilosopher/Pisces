"""Reuse the H05 numeric protocol and syscall boundary for the paired batch update."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h05_paired_core as paired
import h05_contrastive_routing_core as candidate

paired.load_core = candidate.load_core
sys.modules["h05_open_learning_core"] = paired

from h05_open_learning_worker import main

if __name__ == "__main__":
    main()
