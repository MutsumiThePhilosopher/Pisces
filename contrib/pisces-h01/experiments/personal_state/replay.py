"""Frozen CPU engineering panel. No outcome labels enter the runner."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import resource
import time

from continuity_fixture import AsyncCase, Provider, invoke
from experiments.care_loop.native_projection import TypedSample, encode_sample
from pisces_h01.codec import hashed
from pisces_h01.continuity.care_candidate import CareReview, KIND, REVIEW_SOURCE, SOURCE, authority_coordinate
from pisces_h01.continuity.inbox import Observation, stream_fence
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.personal_state import Channel, PersonalState
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from test_workspace import continuity

ROOT = Path(__file__).parent
HOUR = 3_600_000
SUBJECT = "fixture-owner"
SCOPE = "personal-study"
ARMS = ("full", "biography", "reminder", "frozen", "swapped", "no_update", "no_broadcast")


def channels(world):
    pairs = dict.fromkeys((row[0], row[1]) for step in world["steps"] for row in step["events"])
    return {(topic, field): Channel(topic, field, f"personal.{topic}.{field}") for topic, field in pairs}


class NativePanels(AsyncCase):
    settings = {"identity_scope": "informed_test"}

    def options(self, callback, *, strict=False, dynamics=False):
        return dict(calls=8, receive=1024, duration=3_600_000,
                    extra=(Provider(Backend("deepseek", "deepseek-flash", "text", 4,
                                           ("synthetic",), max_output=1024)),),
                    journal=Journal(self.control, clock=self.clock, monotonic=lambda: self.clock()/1000),
                    scheduling=Scheduling(image_cognition=True, image_recall=False, background=3,
                                          workspace_tokens=4096, fresh_ms=HOUR, h02_dynamics=dynamics),
                    options=dict(workspace=True, common_attention=True, care_reviews=callback,
                                 care_review_epoch=strict, multi_reflections=dynamics))

    async def add(self, gate, thread, channel, value, *, until=None, deleted=False):
        j = gate.j
        head = j.get("stream", channel.stream)
        payload = encode_sample(TypedSample(SUBJECT, SCOPE, channel.label, value, until))
        obs = Observation(SOURCE, channel.segment, head.data["revision"] + 1 if head else 1,
                          self.clock(), payload, "synthetic", threads=(thread,),
                          phase="deleted" if deleted else "edited" if head else "final",
                          coverage="missing" if deleted else "covered")
        await gate.inbox.receive(obs)
        return j.get("inbox", obs.id, required=True).ref

    def run_world(self, world, arm, donor):
        traces = []
        startup = self.clock()
        sources = channels(world)
        personal = None
        reminder = []

        def reviews():
            if arm == "no_broadcast" or not personal:
                return ()
            if arm == "reminder":
                # Static due list over first-day evidence. The candidate still
                # crosses the unchanged native freshness/withdrawal boundary.
                return tuple(review for due, review in reminder if self.clock() >= due)
            current = personal.read()
            if arm in ("frozen", "no_update"):
                old = personal.read(cutoff=startup)
                safe = {topic: concern for topic, concern in old.concerns.items()
                        if topic in current.concerns and
                        current.concerns[topic].state not in ("resolved", "paused", "held", "withdrawn")}
                return personal._reviews(replace(old, concerns=safe))
            return personal.reviews()

        async def run(j, thread, gate, provider):
            nonlocal personal
            personal = PersonalState(gate, thread, SUBJECT, SCOPE, sources.values())
            board = gate.compiler.workspace
            by_ref = {}
            for step in world["steps"]:
                self.clock.t = startup + step["hour"] * HOUR
                for topic, field, value, *args in step["events"]:
                    if arm == "biography" and field != "biography":
                        continue
                    if arm == "reminder" and (step["hour"] or field != "expected"):
                        continue
                    due = startup + args[0] * HOUR if args and args[0] is not None else None
                    if arm == "swapped" and field == "biography":
                        value = donor
                    channel = sources[topic, field]
                    ref = await self.add(gate, thread, channel, value, until=due, deleted="deleted" in args)
                    by_ref[ref] = channel.label
                    if arm == "reminder":
                        obs = j.get("inbox", j.get("stream", channel.stream).data["id"]).data["observation"]
                        reminder.append((due, CareReview(thread, SUBJECT, SCOPE, value, (ref,),
                                                         (hashed(obs["content"]),), .5, due + HOUR)))
                cutoff = startup if arm == "frozen" else None
                view = personal.read(cutoff=cutoff)
                if arm == "no_update":
                    frozen = personal.read(cutoff=startup)
                    view = replace(view, concerns={t: c if view.concerns.get(t) and view.concerns[t].state not in
                                                  ("resolved", "paused", "held", "withdrawn") else view.concerns[t]
                                                   for t, c in frozen.concerns.items() if t in view.concerns})
                await board.update(reader=thread)
                await board.drain()
                elected = []
                cursor = j.get("cursor", "board")
                for ident in cursor.data["selected"] if cursor else ():
                    row = j.get("workspace", ident)
                    item = row.data["content"]
                    if board.alive(row, ident):
                        elected.append(dict(kind=item["kind"], publication=row.ref, refs=item["refs"],
                                            sources=[by_ref.get(ref) for ref in item["refs"]],
                                            goal=item["data"].get("goal") if item["kind"] == KIND else None))
                traces.append(dict(world=world["id"], arm=arm, hour=step["hour"], journal=j.frontier,
                                   **asdict(view), elected=elected, actions=len(j.items("action")),
                                   model_calls=len(provider.calls),
                                   reminder_due=[review.goal for due, review in reminder
                                                 if self.clock() >= due]))
            self.assertEqual(replay(self.control).checksum(), j.checksum())
        self.drive(run, **self.options(reviews))
        return traces

class NativeCareAndThought(AsyncCase):
    # Deliberate wire integration arm with a larger standard H01 context
    # ceiling. The cross-day panel keeps its frozen default ceiling.
    settings = {**NativePanels.settings, "context_token_budget": 2400}
    options = NativePanels.options
    add = NativePanels.add

    def test_currentness_wire_and_continuation(self):
        state = None

        async def run(j, thread, gate, provider):
            nonlocal state
            goal = Channel("draft", "goal", "personal.draft.goal")
            phase = Channel("draft", "phase", "personal.draft.phase")
            state = PersonalState(gate, thread, SUBJECT, SCOPE, (goal, phase))
            ref = await self.add(gate, thread, goal, "Prepare the gallery draft")
            board = gate.compiler.workspace
            goal_text = "Prepare the gallery draft"
            segment, resource_ = authority_coordinate(thread, SUBJECT, SCOPE, goal_text)
            allow = Observation(REVIEW_SOURCE, segment, 1, self.clock(),
                                json.dumps(dict(schema="pisces.care.synthetic-review/1", grant=j.grant,
                                                epoch=j.epoch, thread=thread, subject=SUBJECT, scope=SCOPE,
                                                goal=goal_text, allowed=True, generation=1)), "synthetic",
                                coverage="covered", threads=(thread,), effects=(resource_,))
            await gate.inbox.receive(allow)
            threads = Threads(j)
            intro, _ = threads.get(thread)
            threads.revise(thread, intro.version, dict(goal="Review the draft",
                           note="Public: the paper dimensions are known.",
                           questions=["Is the colour proof ready?"], next_action="Compare proof",
                           evidence=[ref]), note_observations=[ref])
            before = state.read().thinking
            current, _ = threads.get(thread)
            threads.transition(thread, current.version, "dormant", "Yield to the new page")
            suspended = state.read().thinking
            self.assertEqual((suspended["state"], suspended["activity"]), ("dormant", "paused"))
            material = ("goal", "note", "questions", "unresolved", "next_action", "evidence", "workset")
            self.assertEqual([suspended[f] for f in material], [before[f] for f in material])
            current, _ = threads.get(thread)
            threads.transition(thread, current.version, "runnable", "The page activity has yielded")
            resumed = state.read().thinking
            self.assertEqual(resumed["state"], "runnable")
            self.assertEqual([resumed[f] for f in material], [before[f] for f in material])
            from pisces_h01.continuity.care_candidate import candidates
            self.assertTrue(state.reviews(), state.read().concerns)
            self.assertTrue(candidates(board, j.clock()), state.reviews())
            await board.update(reader=thread)
            await board.drain()
            result = await gate.submit(invoke(thread, preferred_backend="codex"))
            self.assertTrue(result.usable)
            packet, wire = provider.calls[-1]
            cards = [c for c in continuity(wire).get("image_workspace", ()) if c["kind"] == KIND]
            cursor = j.get("cursor", "board")
            ranked = j.detail(cursor.ref)["facts"]["ranked"]
            self.assertEqual([c["body"]["goal"] for c in cards], ["Prepare the gallery draft"],
                             dict(ranks=[(c["kind"], c["score"], c["reason"]) for c in ranked],
                                  presented=[c["kind"] for c in continuity(wire).get("image_workspace", ())]))
            self.assertTrue(gate.valid(packet.envelope))
            self.assertEqual(before["evidence"], (ref,))
            gate.inbox.deps.begin((stream_fence(phase.stream),))
            try:
                self.assertFalse(state.reviews())
                self.assertFalse(gate.valid(packet.envelope))
            finally:
                gate.inbox.deps.end((stream_fence(phase.stream),))
            await self.add(gate, thread, phase, "declined")
            self.assertEqual(state.read().concerns["draft"].state, "paused")
            self.assertFalse(gate.valid(packet.envelope))
            await self.add(gate, thread, goal, None, deleted=True)
            thought = state.read().thinking
            self.assertIsNone(thought["note"])
            self.assertFalse(thought["evidence"])
            current, _ = threads.get(thread)
            threads.transition(thread, current.version, "archived", "No remaining task")
            self.assertEqual(state.read().thinking["activity"], "archived")
            self.assertFalse(state.reviews())
            self.assertEqual(replay(self.control).checksum(), j.checksum())
            self.assertFalse(j.items("action"))

        self.drive(run, **self.options(lambda: state.reviews() if state else (), strict=True, dynamics=True))


    def test_cold_owner_retains_personal_state_without_old_review_authority(self):
        state, original_thread, original_ref = None, None, None
        goal = Channel("draft", "goal", "personal.draft.goal")
        need = Channel("draft", "need", "personal.draft.need")

        async def initial(j, thread, gate, _provider):
            nonlocal state, original_thread, original_ref
            original_thread = thread
            state = PersonalState(gate, thread, SUBJECT, SCOPE, (goal, need))
            original_ref = await self.add(gate, thread, goal, "Prepare the gallery draft")
            self.assertEqual(state.read().concerns["draft"].state, "active")
            self.assertTrue(state.reviews())
            self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(initial, **self.options(lambda: state.reviews() if state else ()))
        state = None
        self.clock.advance(10)

        async def resumed(j, _new_thread, gate, _provider):
            nonlocal state
            state = PersonalState(gate, original_thread, SUBJECT, SCOPE, (goal, need))
            initial_state = state.read()
            self.assertEqual(initial_state.knowledge[goal.label].ref, original_ref)
            self.assertEqual(initial_state.concerns["draft"].state, "active")
            self.assertFalse(state.reviews())
            await self.add(gate, original_thread, need, "Image rights confirmed")
            self.assertTrue(state.reviews())
            self.assertEqual(replay(self.control).checksum(), j.checksum())
            self.assertFalse(j.items("action"))

        self.drive(resumed, **self.options(lambda: state.reviews() if state else ()))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("--split", choices=("development", "confirmation"), default="confirmation")
    args = cli.parse_args()
    fixtures = json.loads((ROOT / "worlds.json").read_text())
    donors = [r[2] for w in fixtures["confirmation"] for r in w["steps"][0]["events"]
              if r[1] == "biography"]
    args.output.mkdir(parents=True)
    start, cpu = time.monotonic(), time.process_time()
    traces, failures = [], []
    for world in fixtures[args.split]:
        current = {r[2] for r in world["steps"][0]["events"] if r[1] == "biography"}
        donor = next(v for v in donors if v not in current)
        for arm in ARMS:
            case = NativePanels()
            print(world["id"], arm, flush=True)
            try:
                case.setUp()
                traces.extend(case.run_world(world, arm, donor))
            except Exception as error:
                import traceback
                failures.append(dict(world=world["id"], arm=arm, error=str(error), trace=traceback.format_exc()))
            finally:
                case.doCleanups()
    with (args.output / "traces.jsonl").open("w") as stream:
        for row in traces:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=stream)
    (args.output / "failures.json").write_text(json.dumps(failures, indent=2))
    stats = resource.getrusage(resource.RUSAGE_CHILDREN)
    (args.output / "resources.json").write_text(json.dumps(dict(
        wall_seconds=time.monotonic()-start, process_cpu_seconds=time.process_time()-cpu,
        child_cpu_seconds=stats.ru_utime+stats.ru_stime,
        process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        child_peak_rss_kib=stats.ru_maxrss, external_model_calls=0,
        offline_provider_calls=sum(row["model_calls"] for row in traces),
        native_action_rows=sum(row["actions"] for row in traces),
        arms=len(ARMS), worlds=len(fixtures[args.split]), failures=len(failures)), indent=2))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
