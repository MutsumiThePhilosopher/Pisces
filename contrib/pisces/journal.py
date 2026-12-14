"""A local operator's versioned notes. Revisions grant no execution rights."""
import re
import secrets


def visible(note, now):
    if note and note["at"] <= now and not note["value"].get("withdrawn"):
        return note
    return None


def entry(ledger, subject, now):
    if type(subject) is not str or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", subject):
        raise ValueError("invalid journal subject")
    note = ledger.facts(subject).get("note")
    if not note:
        return dict(subject=subject, status="empty", version=0)
    metadata = {k: note[k] for k in ("subject", "source", "at", "version", "id")}
    if visible(note, now):
        return dict(metadata, status="current", text=note["value"]["text"])
    return dict(metadata, status="withdrawn" if note["value"].get("withdrawn") else "pending")


def edit(ledger, message, now):
    old = entry(ledger, message.get("subject"), now)
    expected = message.get("after")
    if type(expected) is not int or expected != old["version"]:
        raise ValueError("journal version changed, read the current entry first")
    if message["command"] == "withdraw-note":
        if old["status"] not in ("current", "pending"):
            raise ValueError("no active note to withdraw")
        # Keep the revision and an empty value for pre-withdrawal readers.
        value = dict(text="", withdrawn=True)
    else:
        text = message.get("text")
        if type(text) is not str or not text.strip() or len(text) > 400:
            raise ValueError("expected 1 to 400 characters of note text")
        value = dict(text=text)
    return dict(id="note-"+secrets.token_hex(12), subject=old["subject"], kind="note",
                source="journal", at=now, version=expected+1, visible_to=["pisces"], value=value)
