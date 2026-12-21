"""Synthetic instance-only trial of image/shared wire-body deduplication."""
import ast
from contextlib import contextmanager
from inspect import getsource
from textwrap import dedent
from types import MethodType
from unittest.mock import patch

from pisces_h01.codec import hashed


def represented(image, frame, row):
    value, proof = row["value"], row["binding"]
    identity = (proof["card"], proof["card_ref"])
    if (value["id"], value["ref"]) != identity:
        return False
    native = [item for item in frame["native_cards"] if (item["id"], item["ref"]) == identity]
    if len(native) != 1:
        return False
    for item in image:
        body = item["body"]
        roots = body.get("source_refs")
        if (item["kind"] == value["kind"] and item["refs"] == [value["ref"]]
                and hashed(body) == native[0]["hash"] and type(roots) is list
                and proof["work_ref"] in roots and set(roots) <= set(row["refs"])
                and "source_refs" not in value["data"]
                and {k: v for k, v in body.items() if k != "source_refs"} == value["data"]):
            return True
    return False


_BLOCK = """
if (field == 'shared_workspace' and inv.role == 'monolith'
        and 'image_workspace' in data
        and _trial_represented(data['image_workspace'], image_frame, row)):
    refs.update(row['refs'])
    labels.update(row['domains'])
    keys.update(row.get('dependencies', ()))
    included.append(dict(kind=field, refs=row['refs'], domains=row['domains'],
                         hash=hashed(row['value']), view=row['binding'],
                         wire_alias='image_workspace'))
    continue
"""


@contextmanager
def install_shared_wire_trial(compiler):
    if compiler.j._domain != "synthetic" or compiler.control.grant.purpose != "synthetic":
        raise RuntimeError("shared wire trial requires a synthetic grant")
    original = type(compiler).compile
    tree = ast.parse(dedent(getsource(original)))
    matches = [(node.body, idx) for node in ast.walk(tree) if isinstance(node, ast.For)
               and ast.unparse(node.target) == "row" and ast.unparse(node.iter) == "shared_view[kind]"
               for idx, item in enumerate(node.body)
               if ast.unparse(item) == "values = data.setdefault(field, [])"]
    if len(matches) != 1:
        raise RuntimeError("native shared compiler anchor changed")
    body, position = matches[0]
    body[position:position] = ast.parse(dedent(_BLOCK)).body
    env = {**original.__globals__, "_trial_represented": represented}
    exec(compile(ast.fix_missing_locations(tree), "<offline shared wire trial>", "exec"), env)  # noqa: S102
    with patch.object(compiler, "compile", MethodType(env["compile"], compiler)):
        yield
