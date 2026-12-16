"""MAP results are built in one place: finish() in inference/results.py.

A solver or search returns a RawMapResults and finish() makes the
MapQueryResults (architecture.rst, "Results are made once").  These tests
read the library's source with ``ast`` and fail if code outside
``inference/results.py`` builds a MapQueryResults, a MapSolution or a
subclass of either.
"""

import ast
import pathlib

PACKAGE_DIR = pathlib.Path(__file__).resolve().parents[3]
RESULTS = PACKAGE_DIR / "algorithms" / "inference" / "results.py"
BASES = {"MapQueryResults", "MapSolution"}


def _library_files():
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        if "tests" not in path.relative_to(PACKAGE_DIR).parts:
            yield path, ast.parse(path.read_text(), filename=str(path))


def _base_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _result_classes(trees):
    """BASES and every class of the library that subclasses one of them."""
    names = set(BASES)
    changed = True
    while changed:
        changed = False
        for _, tree in trees:
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ClassDef)
                    and node.name not in names
                    and any(_base_name(b) in names for b in node.bases)
                ):
                    names.add(node.name)
                    changed = True
    return names


def _builds(call, names):
    """The class ``call`` builds (``C(...)`` or ``C.of(...)``), if one of ``names``."""
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr == "of":
        func = func.value
    name = _base_name(func)
    return name if name in names else None


def test_result_classes_are_found():
    # The subclasses defined next to their methods are found too.
    names = _result_classes(list(_library_files()))
    assert {"IntegerProgramResults", "NetworkFlowSolution"} <= names


def test_only_finish_builds_map_results():
    trees = list(_library_files())
    names = _result_classes(trees)
    found = []
    for path, tree in trees:
        if path == RESULTS:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and (name := _builds(node, names)):
                rel = path.relative_to(PACKAGE_DIR.parent)
                found.append(f"{rel}:{node.lineno}: {name}")
    assert not found, (
        "Build MAP results with a RawMapResults and finish() "
        "(conin.algorithms.inference.results), not directly:\n" + "\n".join(found)
    )
