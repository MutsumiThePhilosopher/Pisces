---
name: chat
description: Paired conversation and delivery receipts
---

Immediate replies belong to the responder. The current communication record identifies
the authorized operation, if any, and the number of parts. Only the paired broker
can deliver a message. The address is fixed. Plain text is limited to 1600 characters
and 3900 UTF-8 bytes per part. Links, addresses, mentions, angle brackets, commands
and credentials are excluded.

With paired history access, continuity conversation takes optional cursor JSON on stdin.
A sent receipt confirms delivery to Slack. Simulated, skipped and unknown are distinct
states. A trajectory entry alone cannot establish delivery. An unknown outcome
does not authorize another attempt.
