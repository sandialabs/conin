import itertools
from collections.abc import Iterator
from typing import Any

from conin.graphical_models import DiscreteBayesianNetwork, DiscreteCPD

from .importing import import_pgmpy


def convert_conin_to_pgmpy_bn(
    conin_pgm: DiscreteBayesianNetwork, check_model: bool = True
) -> Any:
    """
    Convert a conin DiscreteBayesianNetwork to a pgmpy DiscreteBayesianNetwork.

    Parameters
    ----------
    conin_pgm : DiscreteBayesianNetwork
        The conin Bayesian network to convert

    Returns
    -------
    pgmpy.models.DiscreteBayesianNetwork
        The converted pgmpy Bayesian network

    Raises
    ------
    ImportError
        If pgmpy is not available
    TypeError
        If the input is not a conin DiscreteBayesianNetwork
    """
    pgmpy_models = import_pgmpy("pgmpy.models")

    if not isinstance(conin_pgm, DiscreteBayesianNetwork):
        raise TypeError(
            f"Expected conin DiscreteBayesianNetwork, got {type(conin_pgm)}"
        )

    # Create pgmpy model
    pgmpy_pgm = pgmpy_models.DiscreteBayesianNetwork()

    # Add nodes
    for node in conin_pgm.nodes:
        pgmpy_pgm.add_node(node)

    # Convert CPDs and build edges
    pgmpy_cpds = []
    edges: set[tuple[Any, Any]] = set()

    for conin_cpd in conin_pgm.cpds:
        # Convert CPD
        pgmpy_cpd = _convert_conin_cpd_to_pgmpy_cpd(conin_cpd, conin_pgm)

        # Track edges for parent-child relationships
        if conin_cpd.parents:
            for parent in conin_cpd.parents:
                edges.add((parent, conin_cpd.node))

        pgmpy_cpds.append(pgmpy_cpd)

    # Add edges to pgmpy model
    def key_fn(x: tuple[Any, Any]) -> tuple[Any, Any]:
        v, w = x
        if isinstance(v, str):
            v = (v,)
        if isinstance(w, str):
            w = (w,)
        return v, w

    for source, target in sorted(edges, key=key_fn):
        pgmpy_pgm.add_edge(source, target)

    # Add converted CPDs
    for cpd in pgmpy_cpds:
        pgmpy_pgm.add_cpds(cpd)

    # Verify the model
    if check_model:
        pgmpy_pgm.check_model()

    return pgmpy_pgm


def _convert_conin_cpd_to_pgmpy_cpd(
    conin_cpd: DiscreteCPD, conin_pgm: DiscreteBayesianNetwork
) -> Any:
    """
    Convert a single conin DiscreteCPD to pgmpy TabularCPD.

    Parameters
    ----------
    conin_cpd : DiscreteCPD
        The conin CPD to convert
    conin_pgm : DiscreteBayesianNetwork
        The conin model containing state information

    Returns
    -------
    pgmpy.factors.discrete.TabularCPD
        The converted pgmpy CPD
    """
    pgmpy_discrete = import_pgmpy("pgmpy.factors.discrete")
    # Get variable cardinality
    variable_states = conin_pgm.states_of(conin_cpd.node)
    variable_card = len(variable_states)

    #
    # Convert conin dict format to pgmpy 2D array format
    # conin: {0: [0.2, 0.8], 1: [0.9, 0.1]} -> pgmpy: [[0.2, 0.9], [0.8, 0.1]]
    #
    # Handle root nodes (no parents)
    if not conin_cpd.parents:
        values = [[conin_cpd.values[p]] for p in variable_states]

        return pgmpy_discrete.TabularCPD(
            variable=conin_cpd.node,
            variable_card=variable_card,
            values=values,
            state_names={conin_cpd.node: variable_states},
        )

    # Handle nodes with parents
    else:
        values = [list() for _ in range(variable_card)]
        for p in _generate_parent_assignments(conin_cpd.parents, conin_pgm):
            for i, s in enumerate(variable_states):
                values[i].append(conin_cpd.values[p][s])

        # Get parent cardinalities
        evidence_card = [
            len(conin_pgm.states_of(parent)) for parent in conin_cpd.parents
        ]
        variable = conin_cpd.node
        evidence = conin_cpd.parents
        state_names = {variable: conin_pgm.states_of(conin_cpd.node)}
        for parent in evidence:
            state_names[parent] = conin_pgm.states_of(parent)

        return pgmpy_discrete.TabularCPD(
            variable=variable,
            variable_card=variable_card,
            values=values,
            evidence=evidence,
            evidence_card=evidence_card,
            state_names=state_names,
        )


def _generate_parent_assignments(
    parents: list[Any], conin_pgm: DiscreteBayesianNetwork
) -> Iterator[Any]:
    """
    Generate all possible parent assignments in the order expected by pgmpy.

    Parameters
    ----------
    parents : list
        List of parent node names
    conin_pgm : DiscreteBayesianNetwork
        The conin model containing state information

    Returns
    -------
    Generator
        Generator for a list of parent assignments in pgmpy order
    """
    parent_states = [conin_pgm.states_of(parent) for parent in parents]
    if len(parent_states) == 1:
        for val in parent_states[0]:
            yield val
    else:
        for val in itertools.product(*parent_states):
            yield val
