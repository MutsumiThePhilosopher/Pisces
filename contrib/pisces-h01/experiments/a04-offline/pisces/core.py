"""Deterministic S0 baseline for observation, candidate generation and prediction."""

import json

from .storage import encode


class Core:
    @staticmethod
    def observe(state, event, seen_at):
        if event["kind"] not in ("set", "withdraw"):
            return state
        subject = event["subject_ref"]
        previous = state["objects"].get(subject)
        occurred = event.get("occurred_at")
        occurred = seen_at if occurred is None else occurred
        source_order = (event["source_epoch"], event["seq"])
        if previous:
            last_time, last_source, last_epoch, last_seq = previous["order"]
            if occurred < last_time or (event["source"] == last_source and source_order <= (last_epoch, last_seq)):
                return state
        item = {"rev": previous["rev"] + 1 if previous else 1,
                "value": event["value"], "withdrawn": event["kind"] == "withdraw",
                "event_id": event["event_id"], "order": [occurred, event["source"], *source_order]}
        if "schedule" in event:
            item["schedule"] = event["schedule"]
        return {"objects": {**state["objects"], subject: item}}

    @staticmethod
    def export(state):
        return encode(state)

    @staticmethod
    def restore(bundle):
        state = json.loads(bundle)
        if not isinstance(state, dict) or not isinstance(state.get("objects"), dict):
            raise ValueError("invalid state bundle")
        return state

    @staticmethod
    def candidates(state, effects_allowed, due_through):
        result = [{"op": "WAIT"}, {"op": "THINK"}, {"op": "REST"}]
        if effects_allowed:
            result.extend({"op": "record", "object_ref": subject, "expected_rev": item["rev"]}
                          for subject, item in sorted(state["objects"].items())
                          if not item["withdrawn"] and (
                              due_through is None or "schedule" not in item or item["schedule"]["due_at"] <= due_through
                          ))
        return result


class World:
    @staticmethod
    def predict(action):
        return {"outcome": "virtual_file_revision", "revision": action["expected_rev"], "horizon": 1}
