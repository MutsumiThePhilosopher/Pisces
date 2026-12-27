"""Select a frozen numeric update before booting the inherited sealed worker."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))

import h05_relative_feedback_core as comparative

comparative.select_algorithm(sys.argv[3])
sys.modules["h05_open_learning_core"] = comparative

from h05_open_learning_worker import main

if __name__=="__main__":
    main()
