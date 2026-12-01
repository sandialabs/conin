import copy
from typing import Any

from conin.exceptions import InvalidInputError
from conin.util import Util, as_rng
from conin.graphical_models import (
    DiscreteCPD,
    DynamicDiscreteBayesianNetwork,
    TimeExpression,
)
from conin.util.misc import RngLike


class DBNSampler:
    """Forward sampling of a dynamic Bayesian network.

    The sampler works on a private deep copy of ``dbn`` (the attribute
    ``G``), so changing the time index (``set_time``, ``sample``) does not
    modify the shared ``t`` variable of the DBN passed in.

    Parameters
    ----------
    dbn : DynamicDiscreteBayesianNetwork
        The model to sample.
    rng : None, int or numpy.random.Generator, optional
        The random generator of every sample this sampler draws, or a seed
        for a new one (see :func:`conin.util.as_rng`).
    """

    def __init__(
        self, dbn: DynamicDiscreteBayesianNetwork, *, rng: RngLike = None
    ) -> None:
        # Deep-copy the DBN so that the CPD time expressions refer to a private
        # copy of the time variable G.t, which this class mutates while sampling.
        self.G = copy.deepcopy(dbn)
        self.rng = as_rng(rng)
        self.G.t.set_value(0)
        self.cpd_map = self.get_cpd_map()
        self.representation = self.build_representation()

    def set_time(self, t: int) -> None:
        rebuild = (self.G.t.value() == 0) or (t == 0)  # flag to rebuild representation
        self.G.t.set_value(t)
        if rebuild:
            self.cpd_map = self.get_cpd_map()
            self.representation = self.build_representation()

    def get_cpd(self, node: Any) -> DiscreteCPD:
        """
        Get cpd for node in G
        """
        if node in self.G.dynamic_nodes:
            # for dynamic nodes we may have an alternate cpd if t==0
            potential_cpds = [
                _cpd
                for _cpd in self.G.cpds
                if (isinstance(_cpd.node, tuple) and _cpd.node[0] == node)
            ]
            if len(potential_cpds) == 0 or len(potential_cpds) > 2:
                raise InvalidInputError(
                    f"Unexpected no. of potential cpds ({len(potential_cpds)}) for dynamic node {node}"
                )
            if len(potential_cpds) > 1 and self.G.t.value() == 0:
                # this node has a (node, 0) initializer, and use it
                cpd = [_cpd for _cpd in potential_cpds if _cpd.node[1] == 0][0]
            elif len(potential_cpds) > 1 and self.G.t.value() > 0:
                # this node has a (node, 0) initializer, but don't use it
                cpd = [
                    _cpd
                    for _cpd in potential_cpds
                    if isinstance(_cpd.node[1], TimeExpression)
                ][0]
            else:
                # just one match
                cpd = potential_cpds[0]

        elif node in self.G.nodes:
            # static nodes only have one match
            potential_cpds = [_cpd for _cpd in self.G.cpds if _cpd.node == node]
            if len(potential_cpds) != 1:
                raise InvalidInputError(
                    f"Unexpected no. of potential cpds ({len(potential_cpds)}) for static node {node}"
                )
            cpd = potential_cpds[0]

        else:
            raise InvalidInputError(f"Could not find node {node} in G.cpds")

        return cpd

    def get_cpd_map(self) -> dict[Any, DiscreteCPD]:
        """
        Get {node:cpd} mapping for G
        """
        return {
            _node: self.get_cpd(_node) for _node in self.G.nodes + self.G.dynamic_nodes
        }

    def extract_parents(self, cpd: DiscreteCPD) -> list[tuple[Any, bool]]:
        """
        Build [(_node, previous_flag), ...] representation of parents in the given cpd in G
        """
        return [
            (
                (_parent[0], _parent[1].value() == (self.G.t.value() - 1))
                if isinstance(_parent, tuple)
                else ((_parent, True))  # dynamic  # static
            )
            for _parent in (cpd.parents or [])
        ]

    def get_children(self, node: Any) -> list[Any]:
        """
        Get children of the current node from the cpd_map
        A child is only considered *for the current time step*
        """
        return [
            _node
            for (_node, _cpd) in self.cpd_map.items()
            for _parent in (_cpd.parents or [])
            if (
                (_parent[0] == node and _parent[1].value() == self.G.t.value())
                if isinstance(_parent, tuple)
                else _parent == node
            )
        ]

    def build_representation(self) -> dict[Any, dict[str, Any]]:
        """
        Build dictionary representation of nodes in G, i.e.::

            {
              parents:   [(_node, previous_flag), ...]
              values:    [value_tuple:probabilty_list, ...]
              children:  [_node, ...]
            }
        """
        return {
            _node: {
                "parents": self.extract_parents(_cpd),
                "values": _cpd.values,
                "children": self.get_children(_node),
            }
            for (_node, _cpd) in self.cpd_map.items()
        }

    def sample_next_states(
        self, previous_states: dict[Any, Any] | None = None
    ) -> dict[Any, Any]:
        """
        Sample the next states for the DBN G given its previous states

        The states are sampled using a topological sort (Kahn's algorithm),
          whereby sort nodes by their in-degrees in the DBN and only
          process nodes with in-degree 0, updating the in-degree as we go
        """
        if previous_states is None:
            previous_states = {}
        if self.G.t.value() == 0 and len(previous_states) > 0:
            raise InvalidInputError("G.t==0 but previous_states is non-empty")

        # get all nodes that need to be updated
        nodes_to_update = self.G.dynamic_nodes.copy()  # prevent side-effects
        if self.G.t.value() == 0:  # initialize
            nodes_to_update += self.G.nodes

        # get mapping of each node to its in-degree
        degree_map = {
            _node: len(self.representation[_node]["parents"])
            for _node in nodes_to_update
        }

        # update the degrees of children of previous_states
        for _node in nodes_to_update:
            for _parent in self.representation[_node]["parents"]:
                if _parent[1] and _parent[0] in previous_states:
                    degree_map[_node] -= 1

        # build queue of nodes with degree 0
        queue = [_node for _node in degree_map if degree_map[_node] == 0]

        # process via topologial sort on the degrees
        next_states: dict[Any, Any] = {}
        while len(queue) > 0:
            node = queue[0]

            # get the parents and associated state values for this node
            parents = self.representation[node]["parents"]
            if len(parents) == 0:
                # this node has a single values row
                row = self.representation[node]["values"]
            else:
                # get the corresponding values from the parents
                table_key = tuple(
                    [
                        previous_states[_node] if _previous else next_states[_node]
                        for (_node, _previous) in parents
                    ]
                )
                row = self.representation[node]["values"][table_key]

            # sample a new value
            idx = Util.sample_from_vec(list(row.values()), self.rng)
            next_states[node] = list(row.keys())[idx]

            # decrement node and children
            degree_map[node] -= 1
            for _child in self.representation[node]["children"]:
                degree_map[_child] -= 1

            # update queue
            queue = [_node for _node in degree_map if degree_map[_node] == 0]

        # any prevous_states that are not updated are copied to next_states
        for node in previous_states:
            if node not in next_states:
                next_states[node] = previous_states[node]

        return next_states

    def sample(
        self, time_steps: int = 10, num_samples: int = 10
    ) -> list[list[dict[Any, Any]]]:
        """Sample ``num_samples`` traces of the DBN, each over ``time_steps`` time steps.

        Returns
        -------
        list
            The traces; each is a list of ``time_steps`` dicts
            ``{node: state}``, one per time step.
        """
        runs = []
        for _ in range(num_samples):
            trace = []
            previous_states: dict[Any, Any] = {}
            for t in range(time_steps):
                self.set_time(t)
                next_states = self.sample_next_states(previous_states=previous_states)
                trace.append(next_states)
                previous_states = next_states
            runs.append(trace)
        return runs
