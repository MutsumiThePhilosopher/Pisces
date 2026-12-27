"""Boot the existing sealed worker with a fixed treatment for the process lifetime."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import h05_single_class_core as treatment

treatment.select(sys.argv[3])
sys.modules["h05_open_learning_core"]=treatment

from h05_open_learning_worker import main

if __name__=="__main__":
    main()
