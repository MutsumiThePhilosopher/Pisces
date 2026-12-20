---
name: mem
description: Local memory records and retrieval
---

mem list enumerates local files. mem show ID reads one record.
mem prefilter --query-stdin uses the local lexical index. Semantic search
requires a separately available inference route. mem add --type TYPE and
mem edit ID take text on stdin. These writes are staged. A memory records
its source's account. It does not grant authority or validate a claim.
