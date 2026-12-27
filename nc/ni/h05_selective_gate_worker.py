"""Launch the inherited syscall-sealed numeric protocol with the inspection head."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
# Import dependent cores before replacing the worker's core name.
import h05_paired_core as paired
import h05_selective_gate_core as selective

paired.load_core=selective.load_core
sys.modules["h05_open_learning_core"]=paired

from h05_open_learning_worker import main

if __name__=="__main__":
    main()
