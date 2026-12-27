"""Boot the co-observation router inside the existing sealed numerical worker."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import h05_paired_core as paired

sys.modules["h05_open_learning_core"]=paired

from h05_open_learning_worker import main

if __name__=="__main__":
    main()
