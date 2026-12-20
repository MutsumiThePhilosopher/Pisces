"""Candidate seam for applying an externally measured prefix to atomic evidence."""
from collections.abc import Iterable, Sequence


def admissible_prefix(
    ordered_ids: Sequence[str],
    measured_prefix: int,
    groups: Iterable[Iterable[str]],
) -> int:
    """Choose the longest prefix whose evidence groups are whole or absent.

    Group membership must come from verified live source versions at the caller.
    An absent member prevents showing an incomplete group. An ID may occur in
    several groups; giving up one may require rolling back an overlapping group.
    This takes an existing size measurement and never expands the window.
    """
    if type(measured_prefix) is not int or not 0 <= measured_prefix <= len(ordered_ids):
        raise ValueError("measured prefix out of range")
    positions = {event: i for i, event in enumerate(ordered_ids)}
    if len(positions) != len(ordered_ids):
        raise ValueError("duplicate event ID")
    spans = []
    for group in groups:
        members = frozenset(group)
        if not members:
            raise ValueError("empty evidence group")
        present = members & positions.keys()
        if present:
            start = min(positions[event] for event in present)
            end = (max(positions[event] for event in present) + 1
                   if len(present) == len(members) else len(ordered_ids) + 1)
            spans.append((start, end))
    # Descending left endpoint: a rollback can only newly intersect spans
    # with a smaller left endpoint, so a single pass reaches the fixed point.
    for start, end in sorted(spans, reverse=True):
        if start < measured_prefix < end:
            measured_prefix = start
    return measured_prefix
