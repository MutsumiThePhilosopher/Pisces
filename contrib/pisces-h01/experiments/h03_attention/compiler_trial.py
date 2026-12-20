"""Install the candidate only on one synthetic compiler instance in a test."""
import ast
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from inspect import getsource
from textwrap import dedent
from types import MethodType
from unittest.mock import patch

from atomic_clip import admissible_prefix

_ANCHOR = ast.dump(ast.parse("for i, (ident, r, item) in enumerate(rows): pass").body[0].target)
_TRIAL = """
if self.j._domain != "synthetic":
    raise RuntimeError("experimental compiler requires synthetic inputs")
_trial_bound = _trial_prefix(
    [x[0] for x in rows], len(data["deltas"]), _trial_groups(inv)
)
data["deltas"] = data["deltas"][:_trial_bound]
"""


@contextmanager
def install_trial(compiler, groups: Callable[[object], Iterable[Iterable[str]]]):
    """Keep the real compiler's request, capacity check and receipt generation.

    The only inserted block is before it emits the final delta manifest. The
    compiler source is local project code; no input or fixture text becomes
    source. If the shape changes, stop rather than silently moving the trial.
    """
    if compiler.j._domain != "synthetic":
        raise RuntimeError("experimental compiler requires synthetic inputs")
    original = type(compiler).compile
    tree = ast.parse(dedent(getsource(original)))
    function = tree.body[0]
    hits = [
        i for i, node in enumerate(function.body)
        if isinstance(node, ast.For)
        and ast.dump(node.target) == _ANCHOR
        and isinstance(node.iter, ast.Call)
        and ast.unparse(node.iter) == "enumerate(rows)"
    ]
    if len(hits) != 1:
        raise RuntimeError("native compiler manifest anchor changed")
    function.body[hits[0]:hits[0]] = ast.parse(dedent(_TRIAL)).body
    env = {**original.__globals__, "_trial_prefix": admissible_prefix, "_trial_groups": groups}
    exec(compile(ast.fix_missing_locations(tree), "<offline compiler trial>", "exec"), env)  # noqa: S102
    with patch.object(compiler, "compile", MethodType(env["compile"], compiler)):
        yield
