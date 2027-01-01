"""The import rules of ``doc/sphinx/architecture.rst`` (section Layering).

The imports are read from the source with ``ast``, so these tests see every
import, including the ones behind ``try_import``.  Test modules follow the
same layers (see test_tests_follow_the_layers).
"""

import ast
import os
import pathlib
import subprocess
import sys
import textwrap

import conin

PACKAGE_DIR = pathlib.Path(conin.__file__).parent

# Each unit may import the units of the layers below its own.  The units of
# the base and model layers may also import each other: the model layer's
# packages refer to each other at package level, though not in a module-level
# cycle (see test_no_module_level_import_cycles).
LAYERS = [
    {"exceptions", "util", "config", "options", "__about__"},
    {"graphical_models", "constraints"},
    {"constrained_models", "representations", "io"},
    {"algorithms.util"},
    {"algorithms.results"},
    {"algorithms.feasibility"},
    {"algorithms.scoring"},
    # What the full and marginal MAP queries share, the two queries, and
    # map_query, which chooses between them.
    {"algorithms.map.results", "algorithms.map.query_checks"},
    {"algorithms.map.variable_elimination"},
    {"algorithms.map.full_map"},
    {"algorithms.map.marginal_map"},
    {"algorithms.map"},
    {"algorithms.other_queries"},
    {"algorithms.sampling"},
    {"algorithms.learning"},
    # The pgmpy converters: nothing in CONIN uses them (see
    # test_nothing_imports_the_pgmpy_converters).
    {"examples", "algorithms", "util.pgmpy"},
    # The top-level package re-exports the public API (conin.__all__).
    {"conin"},
]
SHARED_LAYERS = (0, 2)

# The modules that need torch.  Only they may be imported inside a function,
# so that ``import conin`` does not import torch.
TORCH_MODULES = (
    "conin.algorithms.util.mvr_kernels",
    "conin.algorithms.map.full_map.mvr.",
    "conin.algorithms.learning.mvr.",
    "conin.algorithms.other_queries.mvr.",
    "conin.algorithms.sampling.mvr.",
)


def _modules():
    """Map each non-test module of conin to its source file."""
    modules = {}
    for path in PACKAGE_DIR.rglob("*.py"):
        parts = path.relative_to(PACKAGE_DIR.parent).with_suffix("").parts
        if "tests" in parts:
            continue
        if parts[-1] == "__init__":
            parts = parts[:-1]
        modules[".".join(parts)] = path
    return modules


MODULES = _modules()


def _test_modules():
    """Map each test module of conin (``<package>/tests/...``) to its source file."""
    modules = {}
    for path in PACKAGE_DIR.rglob("*.py"):
        parts = path.relative_to(PACKAGE_DIR.parent).with_suffix("").parts
        if "tests" in parts:
            if parts[-1] == "__init__":
                parts = parts[:-1]
            modules[".".join(parts)] = path
    return modules


TEST_MODULES = _test_modules()

# Besides their own layer and the ones below, tests may import these to
# build their inputs: the models, the example models and model files.
TEST_FIXTURE_UNITS = {"examples", "graphical_models", "constrained_models", "io"}
TEST_ANYWHERE = ("conin.tests.optional",)


def _is_package(name):
    return _source(name).name == "__init__.py"


def _source(name):
    return MODULES[name] if name in MODULES else TEST_MODULES[name]


def _imports(name):
    """Yield ``(target, lineno, function_level)`` for each conin import of a module.

    ``from X import y`` imports ``X.y`` if that is a module, else ``X``.
    """
    tree = ast.parse(_source(name).read_text(), filename=str(_source(name)))
    package = name if _is_package(name) else name.rpartition(".")[0]
    in_function = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            in_function.update(id(n) for n in ast.walk(node) if n is not node)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[: len(package.split(".")) - node.level + 1]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module
            targets = [
                (
                    f"{module}.{alias.name}"
                    if f"{module}.{alias.name}" in MODULES
                    or f"{module}.{alias.name}" in TEST_MODULES
                    else module
                )
                for alias in node.names
            ]
        else:
            continue
        for target in targets:
            if target == "conin" or target.startswith("conin."):
                yield target, node.lineno, id(node) in in_function


def _unit(name):
    """``"graphical_models"`` for ``conin.graphical_models.x``; ``algorithms`` by subpackage.

    The parts of ``conin.algorithms.map`` that have a layer of their own are
    units too.
    """
    parts = name.split(".")
    if len(parts) == 1:
        return "conin"
    if parts[1:3] == ["algorithms", "map"] and len(parts) > 3:
        unit = ".".join(parts[1:4])
        if any(unit in layer for layer in LAYERS):
            return unit
    if parts[1] == "algorithms" and len(parts) > 2:
        return f"algorithms.{parts[2]}"
    if parts[1:3] == ["util", "pgmpy"]:
        return "util.pgmpy"
    return parts[1]


def _layer(unit):
    for index, layer in enumerate(LAYERS):
        if unit in layer:
            return index
    raise AssertionError(f"{unit!r} is in no layer of LAYERS; add it")


def test_every_unit_is_in_a_layer():
    for name in MODULES:
        _layer(_unit(name))


def test_imports_follow_the_layers():
    violations = []
    for name in sorted(MODULES):
        importer = _unit(name)
        for target, lineno, _ in _imports(name):
            imported = _unit(target)
            if imported == importer:
                continue
            a, b = _layer(importer), _layer(imported)
            if b < a or (a == b and a in SHARED_LAYERS):
                continue
            violations.append(f"{name}:{lineno} ({importer}) imports {target}")
    assert violations == []


def _tested_unit(name):
    """The unit a test module belongs to: that of the package its ``tests`` is in."""
    parts = name.split(".")
    return _unit(".".join(parts[: parts.index("tests")]))


def _top_level_source(target, alias):
    """``from conin import X`` imports X from the package that defines it."""
    obj = getattr(conin, alias, None)
    module = getattr(obj, "__module__", None)
    return module if module and module.startswith("conin.") else target


def _test_imports(name):
    """Like _imports, with ``from conin import X`` resolved to X's package."""
    tree = ast.parse(_source(name).read_text())
    top_level_lines = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "conin":
            top_level_lines.add(node.lineno)
            for alias in node.names:
                yield _top_level_source("conin", alias.name), node.lineno
    for target, lineno, _ in _imports(name):
        if not (target == "conin" and lineno in top_level_lines):
            yield target, lineno


def test_tests_follow_the_layers():
    # A test may import what its package may import, the fixture units, and
    # the tests (helpers) of those.  A test that needs a higher layer (for
    # example, a representation test that calls map_query) belongs with the
    # tests of that layer, so that each package's tests check that package.
    violations = []
    for name in sorted(TEST_MODULES):
        importer = _tested_unit(name)
        for target, lineno in _test_imports(name):
            if target.startswith(TEST_ANYWHERE):
                continue
            parts = target.split(".")
            imported = _tested_unit(target) if "tests" in parts else _unit(target)
            if imported == importer or imported in TEST_FIXTURE_UNITS:
                continue
            a, b = _layer(importer), _layer(imported)
            if b < a or (a == b and a in SHARED_LAYERS):
                continue
            violations.append(f"{name}:{lineno} ({importer}) imports {target}")
    assert violations == []


def test_nothing_imports_the_pgmpy_converters():
    violations = [
        f"{name}:{lineno} imports {target}"
        for name in sorted(MODULES)
        if _unit(name) != "util.pgmpy"
        for target, lineno, _ in _imports(name)
        if _unit(target) == "util.pgmpy"
    ]
    assert violations == []


def test_init_files_only_import_and_list():
    # CONTRIBUTING.md: __init__.py holds the docstring, imports and __all__;
    # functions and classes live in the package's modules.  The MVR packages'
    # __getattr__/__dir__, which load the torch modules lazily, are the
    # exception.
    lazy = {"__getattr__", "__dir__"}
    violations = []
    for name in sorted(MODULES):
        if not _is_package(name):
            continue
        tree = ast.parse(_source(name).read_text())
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in lazy:
                    continue
            elif not isinstance(node, ast.ClassDef):
                continue
            violations.append(f"{name}:{node.lineno} defines {node.name}")
    assert violations == []


def test_function_level_imports_are_only_for_torch():
    violations = [
        f"{name}:{lineno} imports {target} inside a function"
        for name in sorted(MODULES)
        for target, lineno, function_level in _imports(name)
        if function_level and not target.startswith(TORCH_MODULES)
    ]
    assert violations == []


def test_no_module_level_import_cycles():
    # Importing a.b.c also runs the packages a and a.b, unless the importer
    # is inside them (then they are already being imported).
    graph = {}
    for name in MODULES:
        own = {name.rsplit(".", k)[0] for k in range(1, name.count(".") + 1)}
        edges = set()
        for target, _, function_level in _imports(name):
            if function_level:
                continue
            parts = target.split(".")
            for k in range(1, len(parts) + 1):
                prefix = ".".join(parts[:k])
                if prefix != name and prefix not in own and prefix in MODULES:
                    edges.add(prefix)
        graph[name] = edges

    # Tarjan's strongly connected components; a component with more than one
    # module is a cycle.
    index, low, stack, on_stack, cycles = {}, {}, [], set(), []

    def visit(v):
        index[v] = low[v] = len(index)
        stack.append(v)
        on_stack.add(v)
        for w in graph[v]:
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            component = []
            while True:
                w = stack.pop()
                on_stack.discard(w)
                component.append(w)
                if w == v:
                    break
            if len(component) > 1:
                cycles.append(sorted(component))

    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, 10 * len(graph)))
    try:
        for v in sorted(graph):
            if v not in index:
                visit(v)
    finally:
        sys.setrecursionlimit(limit)
    assert cycles == []


def test_import_conin_does_not_import_torch():
    # The MVR packages are imported too: they load their algorithms lazily.  Nor does it look for a MIP solver (conin.config).
    script = textwrap.dedent("""
        import sys

        import conin
        import conin.algorithms.map.full_map.mvr
        import conin.algorithms.learning.mvr
        import conin.algorithms.other_queries.mvr
        import conin.algorithms.sampling.mvr
        import conin.algorithms.util
        import conin.representations.mvr

        loaded = sorted(
            name
            for name in sys.modules
            if name.partition(".")[0] == "torch"
            or name == "conin.algorithms.util.mvr_kernels"
        )
        print(conin.config._find_mip_solver.cache_info().currsize)
        print(loaded)
        """)
    env = dict(os.environ, PYTHONPATH=str(PACKAGE_DIR.parent))
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        cwd=PACKAGE_DIR.parent,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-2:] == ["0", "[]"]
