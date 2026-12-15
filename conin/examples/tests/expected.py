"""The MAP solutions of the examples, as their docstrings give them.

Used by the MAP query tests; ``expected_states(name)`` is the solution of
example ``name`` and ``EXPECTED[name]`` also has the ``map_query`` keyword
arguments (evidence, stop) it is the solution for.
"""

_H0_COUNT = ["h1"] * 3 + ["h0"] * 12
_WEATHER_SUNNY = {
    **{("W", t): "Sunny" for t in range(5)},
    **{("O", t): "Dry" for t in range(5)},
    **{("T", t): "Hot" for t in range(5)},
    **{("H", t): "Low" for t in range(5)},
}
_WIDE_ONES = {("A", i): 1 for i in range(10)}

#: Example name -> (map_query keyword arguments, solution).  The solutions
#: are the ones the examples' docstrings give; every family of a
#: constrained example has the same solution.  ``None``: no solution.
EXPECTED = {
    "two_nodes_mn": ({}, {"A": 0, "B": 1}),
    "abc_mn": ({}, {"A": 2, "B": 2, "C": 1}),
    "abc_ranked_mn": ({}, {"A": 2, "B": 2, "C": 1}),
    "abc_zero_mn": ({}, {"A": 0, "B": 0, "C": 0}),
    "abc_impossible_mn": ({}, None),
    "abc_all_different_mn": ({}, {"A": 0, "B": 2, "C": 1}),
    "abc_ranked_all_different_mn": ({}, {"A": 0, "B": 2, "C": 1}),
    "cancer_bn": (
        {},
        {"Cancer": 1, "Dyspnoea": 1, "Pollution": 0, "Smoker": 1, "Xray": 1},
    ),
    "cancer_dyspnoea_xray_differ_bn": (
        {},
        {"Cancer": 1, "Dyspnoea": 0, "Pollution": 0, "Smoker": 1, "Xray": 1},
    ),
    "simple1_bn": ({}, {"A": 0, "B": 1}),
    "dbda_5_1_bn": (
        {},
        {"disease-state": 1, "test-result1": 1, "test-result2": 1},
    ),
    "holmes_bn": (
        {},
        {"A": "-a", "B": "-b", "E": "-e", "G": "-g", "R": "r", "W": "-w"},
    ),
    "tb2_bn": ({}, {"A": 0, "B": 3, "C": 4}),
    "wide_bn": ({}, {**_WIDE_ONES, ("A", 0): 0, "B": 1}),
    "wide_last_two_not_both_one_bn": (
        {},
        {**_WIDE_ONES, ("A", 0): 0, ("A", 8): 0, "B": 1},
    ),
    "wide_no_adjacent_ones_bn": (
        {},
        {**{("A", i): int(i in (3, 5, 7, 9)) for i in range(10)}, "B": 0},
    ),
    "simple0_dbn": (dict(stop=1), {("Z", 0): 1, ("Z", 1): 0}),
    "simple1_dbn": (
        dict(stop=1),
        {("A", 0): 0, ("A", 1): 1, ("B", 0): 1, ("B", 1): 0},
    ),
    "simple1_steady_dbn": (
        dict(stop=1),
        {("A", 0): 0, ("A", 1): 0, ("B", 0): 1, ("B", 1): 1},
    ),
    "weather_dbn": (dict(stop=4), _WEATHER_SUNNY),
    "weather_two_rainy_dbn": (
        dict(stop=4),
        {
            **_WEATHER_SUNNY,
            ("W", 3): "Rainy",
            ("W", 4): "Rainy",
            ("O", 3): "Wet",
            ("O", 4): "Wet",
            ("T", 4): "Mild",
            ("H", 3): "High",
            ("H", 4): "High",
        },
    ),
    "deterministic_hmm": (
        dict(evidence=["o0", "o1", "o1"]),
        ["h0", "h1", "h1"],
    ),
    "sticky_hmm": (dict(evidence=["o0", "o1", "o0", "o1", "o1"]), ["h1"] * 5),
    "ranked_hmm": (dict(evidence=["o0", "o1", "o0", "o1", "o1"]), ["h0"] * 5),
    "three_state_hmm": (
        dict(evidence=["o0", "o1", "o0", "o1", "o0", "o2"]),
        ["h0"] * 5 + ["h2"],
    ),
    "ranked_three_state_hmm": (dict(evidence=["o0"] * 4), ["h0"] * 4),
    "sticky_h0_count_hmm": (dict(evidence=["o0"] * 15), _H0_COUNT),
    "ranked_h0_cap_hmm": (dict(evidence=["o0"] * 13), ["h1"] * 13),
    "ranked_three_state_h1_cap_hmm": (dict(evidence=["o0"] * 13), ["h0"] * 13),
}


def expected_states(name):
    """The MAP solution of example ``name`` (a copy)."""
    states = EXPECTED[name][1]
    if states is None:
        return None
    return dict(states) if isinstance(states, dict) else list(states)


#: The second best solution of the examples whose solutions are ranked.
SECOND_BEST = {
    "abc_ranked_mn": {"A": 1, "B": 2, "C": 1},
    "abc_ranked_all_different_mn": {"A": 1, "B": 2, "C": 0},
}
