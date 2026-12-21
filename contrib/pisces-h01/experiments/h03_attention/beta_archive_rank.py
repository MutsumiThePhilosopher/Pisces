"""Experiment-only paged archive backend for native H03 image recall."""

from collections.abc import Callable
from contextlib import contextmanager
from itertools import islice
from types import SimpleNamespace
from unittest.mock import patch

from archive_fragments import ArchiveFragments


class ArchiveRanker:
    """Use the signed archive and native ranker without editing native state or prompts."""

    def __init__(
        self,
        loop,
        backend,
        binding,
        *,
        encoder: Callable | None = None,
        pages=24,
        page_rows=6,
        page_bytes=8192,
    ):
        self.loop = loop
        self.j = loop.j
        self.grant = loop.g.grant
        if self.j._domain != "synthetic" or not self.grant.paired_dm:
            raise ValueError("only signed synthetic paired grants")
        if self.grant.backends.get(backend.provider) != backend or getattr(
            loop.g.providers.get(backend.provider), "external", True
        ):
            raise ValueError("experimental backend must be the bound offline provider")
        if not (
            type(pages) is int
            and 1 <= pages <= 24
            and type(page_rows) is int
            and 1 <= page_rows <= (48 if self.grant.native_history else 6)
            and pages * page_rows <= 144
            and type(page_bytes) is int
            and 1024 <= page_bytes <= 65536
        ):
            raise ValueError("experimental archive limits")
        self.domains = frozenset(backend.domains)
        self.pages, self.page_rows, self.page_bytes = pages, page_rows, page_bytes
        self.binding = binding
        self.encoder = encoder
        self.last = None

    def __call__(self, authorized, query):
        from pisces_h01.continuity import cognition_memory
        from pisces_h01.continuity.recall import experiences
        from pisces_h01.continuity.threads import image_recall_current

        domains = self.domains.intersection(authorized)
        cursor = {"limit": self.page_rows, "page_bytes": self.page_bytes}
        records = {}
        buffer = ArchiveFragments()

        def current(ref, kind):
            record = records.get(ref)
            if kind != "workset" or not record:
                return False
            thread = record["thread"]
            with self.j._mutex:
                if not image_recall_current(self.j, ref, thread, domains):
                    return False
                return (
                    self.j.get("workset", thread, required=True).version
                    == record["version"]
                )

        for count in range(1, self.pages + 1):
            page, refs = experiences(
                self.j,
                self.grant,
                SimpleNamespace(domains=domains),
                self.binding,
                cursor,
            )
            rows = page["revisions"]
            if "fragment" in page:
                complete = buffer.append(page, refs)
                if complete is not None:
                    rows = [*rows, complete]
            elif buffer.step is not None:
                raise ValueError("missing archive fragment")
            for row in rows:
                ref, thread = row["step"], row["thread"]
                if ref not in refs or not image_recall_current(
                    self.j, ref, thread, domains
                ):
                    continue
                note = next(
                    (
                        row["material"][f]
                        for f in ("note", "page", "draft", "position")
                        if isinstance(row["material"].get(f), str)
                        and row["material"][f].strip()
                    ),
                    None,
                )
                if note is not None:
                    records[ref] = {
                        "ref": ref,
                        "kind": "workset",
                        "thread": thread,
                        "version": row["version"],
                        "text": note,
                        "when": row["when"],
                    }
            cursor = page.get("next")
            if cursor is None:
                break

        now = self.j.clock()

        def rank(rows):
            return cognition_memory.propose(
                rows,
                query,
                authorize=current,
                encoder=self.encoder,
                now=now,
                limit=3,
                hops=2,
            )

        size = cognition_memory.MAX_RECORDS
        stream = iter(records.values())
        first = list(islice(stream, size))
        tail = list(stream)
        if not tail:
            hits = rank(first)
        else:
            # Keep the three winners of each shard, then compare their native
            # scores in one identical ranker call. This preserves global top-3
            # for independent embeddings with fixed query/time and stable ties.
            # Only workset notes enter this experiment: outgoing graph edges
            # would need a separate cross-shard edge pool.
            finalists = [records[hit["seed"]["ref"]] for hit in rank(first)]
            for start in range(0, len(tail), size):
                finalists.extend(
                    records[hit["seed"]["ref"]]
                    for hit in rank(tail[start : start + size])
                )
            hits = rank(finalists)
        self.last = {
            "pages": count,
            "exhausted": cursor is None,
            "partial_records": int(buffer.step is not None),
            "eligible_records": len(records),
            "rank_input": "signed_authorized_current_workset",
            "encoder": "injected" if self.encoder else "disabled",
            "evidence": tuple(
                (h["seed"]["ref"], records[h["seed"]["ref"]]["version"]) for h in hits
            ),
        }
        return hits

    @contextmanager
    def installed(self):
        """Temporarily test this input path through the real native image compiler."""
        with patch.object(self.loop, "_memory", self):
            yield self
