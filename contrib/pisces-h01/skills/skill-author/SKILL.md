---
name: skill-author
description: Local skill files and metadata
---

A local skill is a directory in SKILLS_DIR with a SKILL.md file. The YAML
front matter uses name and description between lines containing three hyphens.
The body follows the closing delimiter. Optional requirements belong under
metadata.shelllm.requires. The installed parser exposes them via skills show NAME
--requires. skills list --all includes entries with unmet requirements.
In this sandbox, skills show NAME displays the source as data. Installation
and changes to permissions remain under operator control.
