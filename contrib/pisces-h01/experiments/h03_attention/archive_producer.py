"""Bridge paged synthetic archive hits to a producer-local attention revision."""

from nominations import EvidenceHead, Proposal


class ArchiveProducer:
    def __init__(self, journal, authorized, *, name="archive"):
        if journal._domain != "synthetic":
            raise ValueError("synthetic history only")
        self.journal = journal
        self.authorized = frozenset(authorized)
        self.name = name
        self._seen = {}

    def _head(self, thread, ref):
        from pisces_h01.continuity.threads import image_recall_current

        if not image_recall_current(self.journal, ref, thread, self.authorized):
            return None
        return self.journal.get("workset", thread, required=True)

    def publish(self, board, revision, scan, *, priority=.4):
        """Nominate excerpts of completed, current signed workset revisions."""
        from pisces_h01.codec import key

        staged, proposals = {}, []
        for hit in scan.proposals:
            thread, ref = hit["thread"], hit["ref"]
            head = self._head(thread, ref)
            if head is None or head.version != hit["version"]:
                continue
            material = head.data["material"]
            source = next(
                (material[field] for field in ("note", "page", "draft", "position")
                 if isinstance(material.get(field), str) and material[field].strip()),
                None,
            )
            if source is None or source != hit["text"]:
                continue
            root = key("archive-workset", thread)
            if root in staged:
                continue
            staged[root] = (thread, ref)
            excerpt = source[:384]
            body = {"origin": "explicit_archived_workset", "signed_ref": ref,
                    "excerpt": excerpt, "partial_excerpt": len(excerpt) < len(source)}
            proposals.append(Proposal(root, ((root, head.version, body),), priority))
        board.update(self.name, revision, proposals)
        self._seen = staged

    def heads(self):
        """Revalidate before both election and consumption; never resurrect old material."""
        result = {}
        for root, (thread, ref) in self._seen.items():
            head = self._head(thread, ref)
            if head is not None:
                result[root] = EvidenceHead(head.version, tuple(head.domains))
        return result
