---
name: shellm
description: Local Bash execution and history
---

The runtime supplies the active Bash or function protocol. Execution is in a
sandbox with staged local writes. Tool output, exit status and publication receipts
have separate meanings. Commands have no provider, account or control-plane access.

The native trajectory is readable with traj tail and traj show. continuity help,
when present, describes the workset and recall interface. FINAL closes the current
run on successful execution. It confers no extra permissions.
