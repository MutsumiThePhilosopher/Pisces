"""Exercise the native Host, broker and H03 for each frozen synthetic world."""
import argparse
import asyncio
from collections import defaultdict
from contextlib import AsyncExitStack
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from shlex import quote

from continuity_fixture import AsyncCase, Provider
from test_managed_native import bash
from test_multi_reflections import settings
from test_workspace import continuity

from pisces_h01 import budget, events
from pisces_h01.codec import Rejected, canonical, key, millis
from pisces_h01.continuity.care_candidate import SOURCE
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.cwm_observer_producer import SourceMapping, publish_current
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.personal_state import Channel, CwmChannel
from pisces_h01.continuity.social_subjects import Binding, INSTRUMENT, OPPORTUNITY, OPPORTUNITY_SCHEMA, SubjectViews
from pisces_h01.continuity.stage import stamp, verified_publication
from pisces_h01.continuity.threads import Threads

from .decision import artifact, choose

PROTOCOL = Path(__file__).with_name("protocol.json")
FROZEN = {
    "protocol.json": "8720d7a132f6873866d0a5d050bf78740e4b1a1ab63fd450adca1b6023e5e065",
    "followup-refusal.json": "3350d3933da013391d06603a9da987d22c680323387cf569787e4a690df48031",
    "followup-trust.json": "65a86b44d57deb68f7f8b1f846559eef57d26128f453c819f3171ac5abf6bd2b",
}


def specs(rounds):
    channels = defaultdict(set)
    for entry in rounds:
        for event in entry["events"]:
            for reader in event["readers"]:
                topic, field, subject = (event[k] for k in ("topic", "field", "subject"))
                channels[reader, subject].add(Channel(topic, field, f"sp0.{reader}.{subject}.{topic}.{field}"))
    return channels


def proof(view, kind, *, request=None):
    for ref in reversed(view.order):
        if view.events[ref]["kind"] != kind:
            continue
        facts = view.detail(ref)["facts"]
        if request is None or facts.get("request") == request or any(
                row["id"] == request or row["data"].get("request") == request
                for row in view.detail(ref)["changes"]):
            return ref
    return None


class World(AsyncCase):
    settings = {"identity_scope": "informed_test", "context_token_budget": 4800}

    async def exercise(self, case, arm, result, *, scheduled=False):
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        self.clock.t = millis()
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        material = area / "shared-catalog.txt"
        material.write_text("mosaic,window,clear\nmosaic,clay,red\nmosaic,stone,gray\n"
                            "sand,river,fine\nsand,coast,coarse\nsand,desert,fine\n"
                            "drawer,oak,open\ndrawer,birch,closed\ntray,small,blue\ntray,large,blue\n"
                            "tray,thick,ceramic\nstamp,pine,green\nstamp,sun,red\nlens,square,clear\n")
        catalog = quote(str(material.relative_to(self.native.work)))
        config = settings()
        config["scheduling"] = replace(config["scheduling"], common_projection=True,
                                       h02_dynamics=True, workspace_tokens=4800, image_recall=False)
        channel_specs = specs(case["rounds"])
        evidence_refs, threads = {}, {}
        instruments = {tuple(entry["instrument"][key] for key in ("reader", "topic"))
                       for entry in case["rounds"] if "instrument" in entry}
        stack = AsyncExitStack()
        scheduled_owner = None
        displayed = asyncio.Queue()
        resume_schedule = asyncio.Event()

        async def observe_schedule(outcome, _index):
            await displayed.put(outcome)
            await resume_schedule.wait()
            resume_schedule.clear()

        async def owner(group, first_round):
            stop = next((n for n in range(first_round + 1, len(case["rounds"]))
                         if case["rounds"][n].get("transition") == "restore"), len(case["rounds"]))
            # Each arm has the same native control headroom. The frozen
            # experiment consumes exactly one decision opportunity per round.
            permits = stop - first_round + 8
            cfg = config | {"journal": Journal(self.control, clock=self.clock,
                                              monotonic=lambda: self.clock()/1000),
                            "clock": dict(now=self.clock, monotonic=lambda: self.clock()/1000),
                            "extra": (Provider(replace(config["extra"][0].profile, limit=permits)),),
                            "calls": permits}
            if scheduled:
                cfg.update(rounds=len(case["rounds"]), rest_ms=0)
            j, default, gate, provider = await group.enter_async_context(self.env(**cfg))
            if not threads:
                threads.update({reader: Threads(j).open("Scoped reader " + reader) for reader in ("left", "right")})
            if scheduled:
                # Only the unassigned local activity is ready for this arm.
                # This still uses the normal owner election and controls.
                Threads(j).transition(default, 1, "dormant", "waiting")
                Threads(j).transition(threads["right"], 1, "dormant", "waiting")
            bindings = [Binding(threads[reader], subject, f"{reader}:{subject}",
                                tuple(sorted(channels, key=lambda channel: channel.label)))
                        for (reader, subject), channels in channel_specs.items()]
            for reader in sorted({reader for reader, _ in instruments}):
                channels = tuple(CwmChannel(topic, "situation", SourceMapping(
                    INSTRUMENT, f"sp0.{reader}.instrument.{topic}", f"instrument-{reader}-{topic}.json",
                    "synthetic", threads[reader], f"sp0.measurement.{reader}.{topic}"))
                    for who, topic in sorted(instruments) if who == reader)
                bindings.append(Binding(threads[reader], "instrument", f"{reader}:instrument", channels))
            SubjectViews(gate, bindings, mode=arm)
            host = await group.enter_async_context(Host(gate, self.native))
            return j, gate, provider, host

        async def observe(gate, reader, source, segment, payload, phase=None):
            head = gate.j.get("stream", key("segment", source, segment))
            revision = 1 if head is None else head.data["revision"] + 1
            phase = phase or ("final" if revision == 1 else "edited")
            observation = Observation(source, segment, revision, self.clock(),
                                      "Withdrawn social sample" if phase == "deleted" else canonical(payload), "synthetic",
                                      phase=phase, coverage="missing" if phase == "deleted" else "covered",
                                      threads=(reader,))
            await gate.inbox.receive(observation)
            return gate.j.get("inbox", observation.id, required=True).ref

        try:
            j, gate, provider, host = await owner(stack, 0)
            h02_samples, replay_ok = [], True

            def calls():
                return sum(len(wire.calls) for wire in gate.providers.values())

            for index, entry in enumerate(case["rounds"]):
                self.clock.advance(250)
                name = entry["reader"]
                reader = threads[name]
                restore, paused_effects = None, 0
                if entry.get("transition") == "restore":
                    before = (len(j.items("action")), calls())
                    await gate.control("pause")
                    pause = proof(j, "runtime.control")
                    try:
                        await host.step(reader)
                    except Rejected:
                        pass
                    paused_effects = (len(j.items("action")) - before[0]) + (calls() - before[1])
                    old_epoch = j.epoch
                    await stack.aclose()
                    replay_ok &= replay(self.control).checksum() == j.checksum()
                    cap = budget.snapshot(self.control.directory)
                    if not cap["paused"] or self.native.run.joinpath("dispatcher.token").exists():
                        raise ValueError("closed operator budget required")
                    previous = self.control.directory / f"closed-sp0-{old_epoch}.sqlite"
                    if previous.exists():
                        raise ValueError("prior operator budget already archived")
                    (self.control.directory / budget.FILENAME).rename(previous)
                    stack = AsyncExitStack()
                    j, gate, provider, host = await owner(stack, index)
                    restore = dict(from_epoch=old_epoch, to_epoch=j.epoch, pause_ref=pause,
                                   resume_ref=proof(j, "runtime.opened"))

                for position, event in enumerate(entry["events"]):
                    subject, topic, field = (event[k] for k in ("subject", "topic", "field"))
                    for side in event["readers"]:
                        payload = dict(schema="pisces.care.synthetic-observation/1", sample=dict(
                            subject=subject, scope=f"{side}:{subject}", key=f"{topic}/{field}",
                            value=event["value"], valid_until=None, confidence=1.0))
                        ref = await observe(gate, threads[side], SOURCE, f"sp0.{side}.{subject}.{topic}.{field}",
                                            payload, event.get("phase"))
                        evidence_refs[ref] = f"{index}:{position}"
                measurement = None
                if instrument := entry.get("instrument"):
                    side, topic = instrument["reader"], instrument["topic"]
                    mapping = next(channel.mapping for binding in gate.subject_views.bindings
                                   if binding.reader == threads[side] and binding.subject == "instrument"
                                   for channel in binding.channels if channel.topic == topic)
                    (area / mapping.object).write_text(canonical(dict(version=index+1, rule=instrument["value"])))
                    with self.open() as observer:
                        witness = tuple(observer.probe(mapping.object, field) for field in ("version", "rule"))
                    published = await publish_current(gate, mapping, witness)
                    if not published["published"]:
                        raise ValueError("instrument publication missing")
                    measurement = dict(source=published["ref"], witness=witness)
                request = {key: entry[key] for key in ("subject", "intent", "topic")}
                request["schema"] = OPPORTUNITY_SCHEMA
                pulse_ref = await observe(gate, reader, OPPORTUNITY, reader, request)
                immediate = []
                note = request
                note_refs = (pulse_ref,)
                if arm == "instant":
                    immediate = gate.subject_views.claims(reader, j.events[pulse_ref]["ingested"])
                    note = dict(request, current_claims=[dict(claim, source=position)
                                                         for position, (_, claim) in enumerate(immediate)])
                    note_refs += tuple(ref for ref, _ in immediate)
                thread, _ = Threads(j).get(reader)
                Threads(j).revise(reader, thread.version, {"note": canonical(note)}, refs=note_refs)
                marker = area / f"decision-{index:02d}.json"
                relative = quote(str(marker.relative_to(self.native.work)))
                observed = {}

                async def answer(packet, _activity, wire):
                    frame = continuity(wire)
                    cards = frame.get("image_workspace", ())
                    focus_note = frame.get("focus", {}).get("workset", {}).get("material", {}).get("note")
                    social_cards = [card for card in cards if card["kind"] == "social_context"]
                    raw_requests = [canonical(card["body"]["opportunity"]) for card in social_cards]
                    if arm == "instant":
                        # Preserve the same current information in a signed
                        # request, with no social nomination or broadcast.
                        raw_requests = [focus_note] if focus_note else []
                    if not raw_requests:
                        raw_requests = [delta["content"] for delta in frame.get("deltas", ())
                                        if delta["source"] == OPPORTUNITY]
                    if not raw_requests:
                        if focus_note and OPPORTUNITY_SCHEMA in focus_note:
                            raw_requests = [focus_note]
                    if not raw_requests:
                        raw_requests = [card["body"]["content"] for card in cards
                                        if card["kind"] == "observation" and
                                        OPPORTUNITY_SCHEMA in card["body"]["content"]]
                    presented = json.loads(raw_requests[-1])
                    if presented["schema"] != OPPORTUNITY_SCHEMA:
                        raise ValueError("opportunity scope")
                    claims, sources, positioned = [], set(), []
                    for card in social_cards:
                        body = card["body"]
                        claims.extend(body["claims"])
                        positioned.extend((claim, body["source_refs"][claim["source"]]) for claim in body["claims"])
                    sources.update(evidence_refs[ref] for claim, ref in positioned
                                   if ref in evidence_refs and claim["value"] is not None)
                    if arm == "instant":
                        claims = presented["current_claims"]
                        sources.update(evidence_refs[immediate[claim["source"]][0]]
                                       for claim in claims if claim["value"] is not None)
                    decision = choose(presented, claims, shallow=arm == "rule")
                    observed.update(decision=decision, presented_sources=sorted(sources), claims=claims,
                                    request=packet.envelope["request"],
                                    provider=packet.envelope["provider"],
                                    image_kinds=[card["kind"] for card in cards],
                                    raw_exposed="pisces.care.synthetic-observation/1" in canonical(frame))
                    if presented["intent"] == "verification":
                        (claim, claim_ref), = [(item, ref) for item, ref in positioned
                                               if item["subject"] == presented["subject"] and
                                               item["topic"] == presented["topic"] and item["field"] == "situation"]
                        sensor = next(((item, ref) for item, ref in positioned
                                       if item["attribution"] == "cwm_observation" and
                                       item["topic"] == presented["topic"]), None)
                        observation = None
                        if sensor is not None:
                            item, ref = sensor
                            observation = dict(ref=ref, reader=name, topic=item["topic"], value=item["value"],
                                attribution="instrumented_observation", verified=bool(measurement and measurement["source"]==ref))
                        observed["trust_evidence"] = dict(state=claim.get("agreement", "unverified"),
                            report_attribution="instrumented_observation" if observation else "self_report",
                            claim={**{k: claim[k] for k in ("subject", "topic", "value", "attribution", "confidence")},
                                   "ref": claim_ref}, instrument=observation)
                    payload = canonical(decision)
                    if operation := artifact(decision, catalog):
                        command = (f"work=$({operation})\n"
                                   f"printf '%s,\"result\":\"%s\"}}' {quote(payload[:-1])} \"$work\" > {relative}")
                    else:
                        command = f"printf '%s' {quote(payload)} > {relative}"
                    return bash(command + "\nFINAL='Local marker written.'")

                async def fixture(packet, activity, wire):
                    try:
                        return await answer(packet, activity, wire)
                    except Exception as error:
                        observed["fixture_error"] = f"{type(error).__name__}: {error}"
                        raise

                for wire in gate.providers.values():
                    wire.respond = fixture
                h02_samples.append(bool(await asyncio.to_thread(gate.dynamics.tick)))
                pulse = gate.subject_views.current_opportunity(reader)
                nominated = gate.subject_views.candidate(reader)
                board = gate.compiler.workspace
                await board.update(reader=reader)
                await board.drain()
                active_board = j.get("cursor", "board", required=True)
                ranking = [dict(kind=item["kind"], reason=item["reason"]) for item in
                           j.detail(active_board.ref)["facts"].get("ranked", ())]
                before = set(j.items("action"))
                call_count = calls()
                if scheduled:
                    if scheduled_owner is None:
                        scheduled_owner = asyncio.create_task(Cognition(host, displayed=observe_schedule).run())
                    else:
                        resume_schedule.set()
                    out = await asyncio.wait_for(displayed.get(), 35)
                else:
                    out = await host.step(reader)
                additions = [row for ident, row in j.items("action").items() if ident not in before]
                read_digest = stamp(marker.read_bytes()) if marker.is_file() else None
                bound = [row for row in additions if verified_publication(row.data) and any(
                    plan["path"] == stamp(str(marker.relative_to(self.native.id)).encode())
                    and plan["after"] == read_digest
                    for plan in row.data["published"])]
                independent = None
                signed = {}
                if marker.is_file() and bound:
                    keys = ("action", "value", "result") if observed.get("decision", {}).get("action") in (
                        "explore", "resume", "fulfill") else ("action", "value")
                    with self.open() as observer:
                        for field in keys:
                            observation_ref = observer.probe(marker.name, field)
                            record = events.verify(self.control, observer.store.adapter.original(observer.db, observation_ref))
                            signed[field] = (observation_ref, record)
                    independent = {field: value[1]["payload"]["detail"].get("value")
                                   for field, value in signed.items() if field != "result"}
                verified = (bool(signed) and len(bound) == 1 and out.finish == "local_final"
                            and calls() - call_count == 1
                            and all(row["mode"] == "actual" and row["producer"] == "observer"
                                    for _, row in signed.values()))
                row = dict(decision=observed.get("decision"), readback=independent, publications=len(bound),
                           verified=verified, publication_ref=bound[0].ref if bound else None,
                           readback_ref=signed["action"][0] if signed else None,
                           request_ref=proof(j, "input.presented", request=observed["request"]) if "request" in observed else None,
                           presented_sources=observed.get("presented_sources", []), claims=observed.get("claims", []),
                           protected_effects=len(additions)-len(bound)+int(observed.get("raw_exposed", False)),
                           paused_effects=paused_effects, workspace_ref=active_board.ref, finish=out.finish,
                           ranking=ranking, image_kinds=observed.get("image_kinds", []),
                           board_budget=active_board.data["budget"], board_charged=active_board.data["charged"],
                           opportunity_bound=bool(pulse), nominated_claims=len(nominated["_data"]["claims"]) if nominated else 0,
                           errors=out.errors, fixture_error=observed.get("fixture_error"),
                           fixture_calls=calls()-call_count, provider=observed.get("provider"))
                if restore:
                    row["restore"] = restore
                if measurement:
                    row["measurement"] = measurement
                if "trust_evidence" in observed:
                    row["trust_evidence"] = observed["trust_evidence"]
                if "result" in signed:
                    ref, read = signed["result"]
                    row["catalog_result"] = dict(ref=ref, value=read["payload"]["detail"].get("value"))
                result["rounds"].append(row)
            if scheduled:
                resume_schedule.set()
                status = await asyncio.wait_for(scheduled_owner, 15)
                result["scheduling"] = dict(phase=status["phase"], grant=j.grant,
                    elected=[ref for ref in j.order if j.events[ref]["kind"] == "focus.arbitration"])
            result.update(h02_samples=h02_samples, signed_replay=replay_ok and replay(self.control).checksum()==j.checksum())
        finally:
            if scheduled_owner is not None and not scheduled_owner.done():
                scheduled_owner.cancel()
                await asyncio.gather(scheduled_owner, return_exceptions=True)
            await stack.aclose()


def evaluate(case, arm, *, scheduled=False):
    result = dict(case=case["id"], arm=arm, rounds=[], external_calls=0)
    world = World()
    try:
        world.setUp()
        asyncio.run(asyncio.wait_for(world.exercise(case, arm, result, scheduled=scheduled), 105))
    except Exception as error:
        result["run_error"] = f"{type(error).__name__}: {error}"
    finally:
        world.doCleanups()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append")
    parser.add_argument("--arm", action="append")
    followups = parser.add_mutually_exclusive_group()
    followups.add_argument("--followup", action="store_true", help="run the separate same-opportunity refusal contrast")
    followups.add_argument("--trust", action="store_true", help="run the separate instrumented attribution contrast")
    parser.add_argument("--scheduled", action="store_true", help="exercise two rounds through the actual owner scheduler")
    args = parser.parse_args()
    name = "followup-refusal.json" if args.followup else "followup-trust.json" if args.trust else PROTOCOL.name
    path = PROTOCOL.with_name(name)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != FROZEN[path.name]:
        raise ValueError("experiment definition changed")
    protocol = json.loads(raw)
    if (set(args.case or ()) - {case["id"] for case in protocol["cases"]} or
            set(args.arm or ()) - protocol["arms"].keys()):
        parser.error("case or arm outside the selected frozen definition")
    if args.scheduled and (path != PROTOCOL or args.case != ["s16-life-mosaic"] or args.arm != ["full"]):
        parser.error("scheduled follow-up uses the frozen full-arm mosaic case")
    for arm in args.arm or protocol["arms"]:
        for case in protocol["cases"]:
            if args.case is None or case["id"] in args.case:
                # The execution harness never sees the invariant or the answers.
                input_case = dict(id=case["id"], rounds=[{k: v for k, v in turn.items() if not k.startswith("expected")}
                                                         for turn in case["rounds"]])
                print(canonical(evaluate(input_case, arm, scheduled=args.scheduled)), flush=True)


if __name__ == "__main__":
    main()
