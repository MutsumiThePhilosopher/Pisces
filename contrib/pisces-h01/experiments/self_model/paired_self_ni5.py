"""Enable the frozen self snapshot in the sustained Care/CWM/desktop/NI-5 replay."""
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from experiments.three_line_integration import native_sustained_advisory as native


settings = native.settings
read = native.continuity


def enable():
    cfg = settings()
    cfg["scheduling"] = replace(cfg["scheduling"], h02_dynamics=True, self_model=True)
    return cfg


def observed(wire):
    frame = read(wire)
    view = frame["h02_state"]
    snapshot = view["self_snapshot"]
    assert snapshot["authority"] is None
    assert snapshot["continuity"]["membership"] == "persistent_state"
    assert snapshot["providers"]["codex"]["membership"] == "external_service"
    assert snapshot["instruments"]["desktop"]["control"] == "permit_scoped"
    assert snapshot["instruments"]["desktop"]["available"]
    path = Path(os.environ["PISCES_SELF_JOINED_WIRE"])
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(h02=view["source"], thread=frame["thread"],
                                     desktop=snapshot["instruments"]["desktop"],
                                     authority=snapshot["authority"]), sort_keys=True) + "\n")
    return frame



def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(native.SustainedAdvisory)
    with patch.object(native, "settings", enable), patch.object(native, "continuity", observed):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    return int(not result.wasSuccessful())


if __name__ == "__main__":
    raise SystemExit(main())
