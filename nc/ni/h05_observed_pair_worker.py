"""Boot the already-sealed numerical runtime with one immutable pair treatment."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import h05_observed_pair_core as comparative

comparative.select(sys.argv[3])
sys.modules["h05_open_learning_core"]=comparative

from h05_open_learning_worker import main

if __name__=="__main__":
    main()
