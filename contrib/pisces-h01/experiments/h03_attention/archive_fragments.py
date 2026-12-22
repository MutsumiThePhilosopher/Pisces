"""Validated assembly of a bounded history fragment sequence."""
import json
from dataclasses import dataclass, field


@dataclass
class ArchiveFragments:
    step: str | None = None
    record_hash: str | None = None
    offset: int = 0
    parts: list[str] = field(default_factory=list)

    def append(self, page, refs):
        from pisces_h01.codec import hashed

        ref = page["record_step"]
        if refs != [ref] or not page["fragment"]:
            raise ValueError("fragment source mismatch")
        if self.step is None:
            self.step, self.record_hash = ref, page["record_hash"]
        if (self.step != ref or self.record_hash != page["record_hash"]
                or self.offset != page["offset"]):
            raise ValueError("fragment discontinuity")
        self.parts.append(page["fragment"])
        self.offset += len(page["fragment"])
        cursor = page.get("next", {})
        if cursor.get("offset") is not None:
            if cursor["offset"] != self.offset or cursor.get("record_hash") != self.record_hash:
                raise ValueError("fragment cursor mismatch")
            return None
        row = json.loads("".join(self.parts))
        if row.get("step") != ref or hashed(row) != self.record_hash:
            raise ValueError("fragment payload mismatch")
        self.step, self.record_hash, self.offset = None, None, 0
        self.parts.clear()
        return row
