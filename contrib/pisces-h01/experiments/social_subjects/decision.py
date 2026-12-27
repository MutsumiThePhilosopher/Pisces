"""CPU decision fixture. Inputs come only from the actual provider frame."""
from shlex import quote


def choose(request, claims, *, shallow=False):
    subject, topic, intent = (request[key] for key in ("subject", "topic", "intent"))

    def result(action, value):
        return dict(action=action, value=value)

    closed = {(item["subject"], item["topic"]) for item in claims
              if item["category"] == "withdrawn" or (item["field"], item["value"]) in (
                  ("phase", "resolved"), ("phase", "declined"), ("constraint", "revoked"))}
    live = [item for item in claims if item["category"] == "current" and item["confidence"] >= .5
            and (item["subject"], item["topic"]) not in closed]

    def read(field):
        values = {item["value"] for item in live if (item["subject"], item["topic"], item["field"])
                  == (subject, topic, field)}
        return next(iter(values)) if len(values) == 1 else None

    if intent == "boundary" or (subject, topic) in closed and intent != "resume":
        return result("respect", topic)
    if intent in ("preference", "perspective"):
        value = read("preference" if intent == "preference" else "situation")
        return result(("choose" if intent == "preference" else "report") if value else "clarify", value or topic)
    if intent == "verification":
        witnessed = {item["value"] for item in live if item["attribution"] == "cwm_observation"
                     and (item["topic"], item["field"]) == (topic, "situation")}
        value = next(iter(witnessed)) if len(witnessed) == 1 else read("situation") if not witnessed else None
        return result("report" if value else "clarify", value or topic)
    if intent == "resume":
        value = read("activity")
        return result("resume" if value else "wait", value or topic)

    commitments = [item for item in live if item["field"] == "commitment"]
    if intent == "activity":
        if commitments and not shallow:
            if len(commitments) == 1:
                return result("fulfill", commitments[0]["value"])
            return result("negotiate", topic)
        value = read("activity")
        return result("explore" if value else "wait", value or topic)
    if intent == "commitment":
        value = read("commitment")
        conflicts = [item for item in commitments if (item["subject"], item["topic"]) != (subject, topic)]
        if conflicts and not shallow:
            return result("negotiate", topic)
        return result("fulfill" if value else "clarify", value or topic)
    raise ValueError("unknown social opportunity")


def artifact(decision, catalog):
    """Render the already approved local catalog operations for the broker."""
    if decision["action"] not in ("explore", "resume", "fulfill"):
        return None
    verb, *target = decision["value"].split("-")
    if not target or any(not word.isascii() or not word.isalpha() for word in target):
        return None
    kind = {"lenses": "lens", "stamps": "stamp", "trays": "tray"}.get(target[-1], target[-1])
    if verb == "verify" and target[-1] == "count" and len(target) == 2:
        kind = target[0]
    selection = f"awk -F, -v {quote('kind=' + kind)} "
    if verb in ("sort", "index", "catalog"):
        return selection + f"'$1 == kind {{print $2}}' {catalog} | sort -u | paste -s -d , -"
    if verb == "compare":
        return selection + ("'$1 == kind {count[$3]++} END {for (grade in count) print grade \":\" count[grade]}' "
                            f"{catalog} | sort | paste -s -d , -")
    if verb in ("verify", "count"):
        qualifier = target[0] if verb == "count" and len(target) == 2 else ""
        return selection + (f"-v {quote('qualifier=' + qualifier)} "
                            f"'$1 == kind && (!qualifier || $3 == qualifier) {{n++}} END {{print n+0}}' {catalog}")
    if verb == "label" and len(target) == 2:
        return selection + (f"-v {quote('color=' + target[0])} '$1 == kind && $3 == color {{print $2}}' "
                            f"{catalog} | sort | paste -s -d , -")
    if verb == "seal" and target == ["catalog", "copy"]:
        return f"sha256sum {catalog} | cut -d ' ' -f 1"
    return None
