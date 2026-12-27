"""Boot one fixed prompt router in the inherited sealed numerical runtime."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import h05_prompt_routing_core as routed

routed.select(sys.argv[3])
sys.modules["h05_open_learning_core"]=routed

from h05_open_learning_worker import main

if __name__=="__main__":
    main()
