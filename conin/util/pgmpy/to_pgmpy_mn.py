import itertools
from typing import Any, cast

from conin.graphical_models import DiscreteMarkovNetwork

from .importing import import_pgmpy


def convert_conin_to_pgmpy_mn(
    conin_pgm: DiscreteMarkovNetwork, check_model: bool = True
) -> Any:
    """
    Convert a conin DiscreteMarkovNetwork to a pgmpy DiscreteMarkovNetwork.

    Parameters
    ----------
    conin_pgm : DiscreteMarkovNetwork
        The conin Markov network to convert

    Returns
    -------
    pgmpy.models.DiscreteMarkovNetwork
        The converted pgmpy Markov network

    Raises
    ------
    ImportError
        If pgmpy is not available
    TypeError
        If the input is not a conin DiscreteMarkovNetwork
    """
    pgmpy_models = import_pgmpy("pgmpy.models")
    pgmpy_discrete = import_pgmpy("pgmpy.factors.discrete")

    if not isinstance(conin_pgm, DiscreteMarkovNetwork):
        raise TypeError(f"Expected conin DiscreteMarkovNetwork, got {type(conin_pgm)}")

    # Create pgmpy model
    pgmpy_pgm = pgmpy_models.DiscreteMarkovNetwork()

    # Add nodes
    for node in conin_pgm.nodes:
        pgmpy_pgm.add_node(node)

    # Convert factors
    pgmpy_factors = []

    for conin_factor in conin_pgm.factors:
        # Convert factor
        # import pprint
        # print("")
        # pprint.pprint(conin_factor.values)
        # pprint.pprint(conin_pgm.states)
        # pprint.pprint( list(conin_factor.assignments(conin_pgm.states) ))
        # The model's factors are normalized: their values are dicts.
        table = cast(dict, conin_factor.values)
        if len(conin_factor.nodes) == 1:
            values = [
                table.get(v, conin_factor.default_value)
                for v in conin_pgm.states[conin_factor.nodes[0]]
            ]
        else:
            slist = [conin_pgm.states[node] for node in conin_factor.nodes]
            values = [
                table.get(assignment, conin_factor.default_value)
                for assignment in itertools.product(*slist)
            ]

        pgmpy_factor = pgmpy_discrete.DiscreteFactor(
            variables=conin_factor.nodes,
            cardinality=[len(conin_pgm.states[v]) for v in conin_factor.nodes],
            values=values,
            state_names={v: list(conin_pgm.states[v]) for v in conin_factor.nodes},
        )

        # Track edges for parent-child relationships
        # if conin_factor.parents:
        #    for parent in conin_factor.parents:
        #        edges.add((parent, conin_factor.node))

        pgmpy_factors.append(pgmpy_factor)

    # Add edges to pgmpy model
    pgmpy_pgm.add_edges_from(conin_pgm.edges)

    # Add converted factors
    for factor in pgmpy_factors:
        pgmpy_pgm.add_factors(factor)

    # Verify the model
    if check_model:
        pgmpy_pgm.check_model()

    return pgmpy_pgm
