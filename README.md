<img src="doc/sphinx/logos/conin_logo_large.png" align="center" alt="CONIN Logo" width="450"/>
A Python library that supports constrained analysis and learning for probabilistic graphical models.

--------------------------------------------------------------------------------

[![Pytest Tests](https://github.com/sandialabs/conin/actions/workflows/pytest.yml/badge.svg?branch=main)](https://github.com/sandialabs/conin/actions/workflows/pytest.yml?query=branch%3Amain)
[![codecov](https://codecov.io/gh/sandialabs/conin/branch/main/graph/badge.svg)](https://codecov.io/gh/sandialabs/conin)
[![Documentation Status](https://readthedocs.org/projects/conin/badge/?version=latest)](https://conin.readthedocs.io/en/latest/)
[![GitHub contributors](https://img.shields.io/github/contributors/sandialabs/conin.svg)](https://github.com/sandialabs/conin/graphs/contributors)
[![Merged PRs](https://img.shields.io/github/issues-pr-closed-raw/sandialabs/conin.svg?label=merged+PRs)](https://github.com/sandialabs/conin/pulls?q=is:pr+is:merged)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## Overview

Conin supports constrained inference and learning for hidden Markov models, Bayesian networks, dynamic Bayesian networks, and Markov networks. It includes native model classes, reusable constraint declarations, HMM learning utilities, examples, and interfaces to optional backends such as Pyomo-compatible solvers and Toulbar2. Models can be read from and written to UAI, BIF, Toulbar2 CFN and JSON files.

## Installation

Install Conin from a local checkout with:

```
python -m pip install -e .
```

Optional extras are available for documentation, tests, and the optional backends:

```
python -m pip install -e '.[docs]'
python -m pip install -e '.[test]'
python -m pip install -e '.[pgmpy]'     # converting models to and from pgmpy
python -m pip install -e '.[toulbar2]'  # Toulbar2 inference
python -m pip install -e '.[torch]'     # the MVR algorithms
python -m pip install -e '.[regex]'     # mvr_regex
```

Conin 2.0 reorganised the package (models in `conin.graphical_models`,
constrained models in `conin.constrained_models`, algorithms by backend under
`conin.algorithms.map.full_map`, `conin.algorithms.learning`,
`conin.algorithms.sampling` and `conin.algorithms.scoring`). Old import paths
were removed without aliases; see
[CHANGELOG.md](CHANGELOG.md) for the migration table.

Optional backends and solver requirements are described in the backend
requirements page in the documentation.

## Documentation

The documentation is published on Read the Docs:

<https://conin.readthedocs.io/en/latest/>

Useful starting points include:

- Quickstart and installation
- Selected examples
- Backend and optional dependency guide
- Model conversion and I/O
- HMM learning
- API reference
- Architecture and design notes (for contributors)

To build the documentation locally:

```
python -m pip install -e '.[docs]'
python -m sphinx -b html doc/sphinx doc/sphinx/_build/html
```

The generated HTML is written to `doc/sphinx/_build/html`.

### Notebooks

As an alternative to the documentation, the Jupyter notebooks in
[`doc/notebooks/`](doc/notebooks/) walk through Conin with runnable examples:

- [`HMM_basics`](doc/notebooks/HMM_basics.ipynb),
  [`BN_basics`](doc/notebooks/BN_basics.ipynb),
  [`DBN_basics`](doc/notebooks/DBN_basics.ipynb) and
  [`MN_basics`](doc/notebooks/MN_basics.ipynb): building each model type
- [`constraints`](doc/notebooks/constraints.ipynb): declaring constraints
- [`inference`](doc/notebooks/inference.ipynb): MAP queries with every
  inference method
- [`MVR/`](doc/notebooks/MVR/): the MVR (mediation variable) algorithms,
  starting with [`overview`](doc/notebooks/MVR/overview.ipynb) (these need
  the `torch` extra; `regex_tutorial` needs the `regex` extra)

Some notebooks use the optional backends (pytoulbar2, a MIP solver).

## Testing

Conin tests can be executed using pytest:

```
cd conin
pytest .
```

Tests that need an optional backend (pytoulbar2, torch, a MIP solver)
are skipped when it is not installed. The notebooks in `doc/notebooks/` are
run with `pytest --nbmake --nbmake-kernel=python3 -n auto doc/notebooks/*.ipynb doc/notebooks/MVR/*.ipynb`.

If the pytest-cov package is installed, pytest can provide coverage statistics:

```
cd conin
pytest --cov=conin .
```

The following options list the lines that are missing from coverage tests:
```
cd conin
pytest --cov=conin --cov-report term-missing .
```

Note that pytest coverage includes coverage of test files themselves.  This gives a somewhat skewed sense of coverage for the code base, but it helps identify tests that are omitted or not executed completely.

## Contributing

Contributions are welcome, from inside and outside Sandia: bug reports,
questions, documentation fixes and new features. See
[CONTRIBUTING.md](CONTRIBUTING.md) for how to get started, the development
setup and the project's conventions, and use the
[issue tracker](https://github.com/sandialabs/conin/issues) for bugs and
questions.
