"""Stage a fixed sparse revision rule in the inherited numerical worker."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import h05_sparse_revision_core as sparse

sparse.select_rule(sys.argv[3])
sys.modules["h05_open_learning_core"]=sparse

from h05_open_learning_worker import main

if __name__=="__main__":
    main()
