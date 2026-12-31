"""The options classes: validation, ``applies`` conditions and read tracking."""

import pytest

from conin.exceptions import InvalidInputError
from conin.options import (
    OPTIONS,
    AStarMapOptions,
    Context,
    IntegerProgramMapOptions,
    Options,
    OptionsBugError,
    When,
    finish,
    parse,
    start,
)

MN = Context(model="mn")
HMM = Context(model="hmm")


def _started(context=MN, **kwds):
    opts = parse("full_map", "integer_program", None, kwds, "q")
    start(opts, context, "q")
    return opts


def _read_all_applicable(opts, context):
    for name in type(opts).model_fields:
        if opts._applies(name, context):
            getattr(opts, name)


def test_unknown_option_raises_type_error_naming_the_options():
    with pytest.raises(
        TypeError,
        match=r"^Unexpected options for q: solvr \(it takes: ip_formulation, solver, ",
    ):
        parse("full_map", "integer_program", None, dict(solvr="glpk"), "q")


def test_wrong_value_raises_invalid_input_error():
    with pytest.raises(
        InvalidInputError, match=r"^Invalid options for q: num_solutions='x': "
    ):
        parse("full_map", "a_star", None, dict(num_solutions="x"), "q")


def test_option_that_does_not_apply_raises_before_the_query():
    with pytest.raises(
        InvalidInputError,
        match=r"^Option 'c5_user_cuts' of q applies only when solver='gurobi' "
        "and use_cut_generation=True$",
    ):
        _started(solver="glpk", c5_user_cuts=True)


def test_defaults_that_do_not_apply_are_not_errors():
    _started(HMM)  # solution_with_evidence (default) does not apply to an HMM


def test_reading_an_option_that_does_not_apply_is_a_bug():
    opts = _started(HMM)
    with pytest.raises(
        OptionsBugError, match="'solution_with_evidence', which does not apply"
    ):
        opts.solution_with_evidence


def test_an_applicable_option_never_read_is_a_bug():
    opts = _started(solver="glpk")
    _read_all_applicable(opts, MN)
    finish(opts, "q")
    opts = _started(solver="glpk")
    opts.solver
    with pytest.raises(
        OptionsBugError,
        match=r"did not use the options \['ip_formulation', 'solver_options'",
    ):
        finish(opts, "q")


def test_reads_while_building_and_checking_are_not_counted():
    opts = _started(solver="gurobi", use_cut_generation=True)
    assert opts._read == set()


def test_none_ip_formulation_is_the_default():
    assert _started(ip_formulation=None).ip_formulation == "markov_network"


def test_options_object_is_copied_and_checked():
    given = AStarMapOptions(num_solutions=2)
    opts = parse("full_map", "a_star", given, {}, "q")
    assert opts is not given and opts.num_solutions == 2
    assert opts.model_fields_set == {"num_solutions"}
    with pytest.raises(TypeError, match="not both"):
        parse("full_map", "a_star", given, dict(progress=True), "q")
    with pytest.raises(TypeError, match="takes options of class AStarMapOptions"):
        parse("full_map", "a_star", IntegerProgramMapOptions(), {}, "q")


def test_options_are_frozen():
    with pytest.raises(Exception):
        AStarMapOptions().num_solutions = 3


@pytest.mark.parametrize("key", sorted(OPTIONS), ids="-".join)
def test_every_condition_names_a_field_or_the_context(key):
    cls = OPTIONS[key]
    assert issubclass(cls, Options)
    for name in cls.model_fields:
        condition = cls._condition(name)
        if condition is None:
            continue
        for other in condition.conditions:
            assert other in cls.model_fields or other in When.CONTEXT_NAMES, (
                key,
                name,
                other,
            )
        assert str(condition)

    # Conditions may name options with conditions of their own, without a cycle.
    def depends(name, seen):
        condition = cls._condition(name)
        for other in condition.conditions if condition else ():
            assert other not in seen, (key, name, other)
            if other in cls.model_fields:
                depends(other, seen | {other})

    for name in cls.model_fields:
        depends(name, {name})


def test_get_reads_an_option_only_where_it_applies():
    opts = _started(HMM, solver="glpk")
    assert opts.get("solution_with_evidence") is False
    assert "solution_with_evidence" not in opts._read
    opts = _started(MN, solver="glpk", solution_with_evidence=True)
    assert opts.get("solution_with_evidence") is True
    assert "solution_with_evidence" in opts._read


def test_with_default_fills_unset_options_only():
    from conin.options import with_default

    opts = parse("full_map", "integer_program", None, dict(solver_output=True), "q")
    filled = with_default(opts, "q", solver="gurobi", solver_output=False)
    assert filled.solver == "gurobi" and filled.solver_output is True
    assert filled.model_fields_set == {"solver", "solver_output"}
    # The solver found decides what applies: cuts need gurobi.
    start(
        with_default(
            parse(
                "full_map",
                "integer_program",
                None,
                dict(c5_user_cuts=True, use_cut_generation=True),
                "q",
            ),
            "q",
            solver="gurobi",
        ),
        MN,
        "q",
    )


@pytest.mark.parametrize(
    "kwds",
    [
        dict(num_solutions="3"),
        dict(num_solutions=2.0),
        dict(num_solutions=True),
        dict(progress="no"),
        dict(progress=1),
        dict(max_time="5"),
    ],
    ids=repr,
)
def test_values_are_not_converted(kwds):
    # Strict: a string or float where an int or bool belongs is an error,
    # not converted ("no" would have become False).
    with pytest.raises(InvalidInputError, match="^Invalid options for q: "):
        parse("full_map", "a_star", None, kwds, "q")


def test_numpy_scalars_and_ints_for_floats_are_taken():
    import numpy as np

    opts = parse(
        "full_map",
        "a_star",
        None,
        dict(num_solutions=np.int64(3), progress=np.True_, max_time=np.float32(0.5)),
        "q",
    )
    assert (opts.num_solutions, opts.progress, opts.max_time) == (3, True, 0.5)
    assert type(opts.num_solutions) is int and type(opts.progress) is bool
    assert parse("full_map", "a_star", None, dict(max_time=2), "q").max_time == 2.0


def test_file_options_take_paths():
    import pathlib

    opts = parse(
        "full_map", "toulbar2", None, dict(write_uai_file=pathlib.Path("m.uai")), "q"
    )
    assert opts.write_uai_file == pathlib.Path("m.uai")


@pytest.mark.parametrize("method", ["integer_program", "a_star"])
@pytest.mark.parametrize("value", [0, -1])
def test_num_solutions_is_at_least_one(method, value):
    with pytest.raises(
        InvalidInputError, match="num_solutions=.*greater than or equal to 1"
    ):
        parse("full_map", method, None, dict(num_solutions=value), "q")


def test_topas_method_applies_only_to_or_topas():
    opts = _started(solver="or_topas", topas_method="gurobi_solution_pool")
    assert opts.topas_method == "gurobi_solution_pool"
    with pytest.raises(InvalidInputError, match="applies only when solver='or_topas'"):
        _started(solver="glpk", topas_method="balas")
    with pytest.raises(InvalidInputError, match="topas_method='nope'"):
        _started(solver="or_topas", topas_method="nope")


def test_several_solutions_need_or_topas():
    from conin.options import with_default

    parse("full_map", "integer_program", None, dict(num_solutions=3, solver="or_topas"), "q")
    with pytest.raises(
        InvalidInputError, match="num_solutions=3 needs solver='or_topas'"
    ):
        parse("full_map", "integer_program", None, dict(num_solutions=3, solver="glpk"), "q")
    # Without a solver it is checked once fmap_query fills in the default one.
    opts = parse("full_map", "integer_program", None, dict(num_solutions=3), "q")
    with pytest.raises(InvalidInputError, match="needs solver='or_topas'"):
        with_default(opts, "q", solver="glpk")


@pytest.mark.parametrize(
    "method,old",
    [
        ("integer_program", "tee"),
        ("integer_program", "quiet"),
        ("integer_program", "debug"),
        ("toulbar2", "verbose"),
        ("a_star", "debug"),
        ("integer_program", "timing"),
        ("toulbar2", "timing"),
        ("variable_elimination", "timing"),
        ("a_star", "timing"),
    ],
)
def test_old_output_option_names_raise(method, old):
    # tee, quiet and toulbar2's verbose became solver_output, debug and the
    # timing keyword became progress; the old names are unknown options.
    with pytest.raises(TypeError, match=f"Unexpected options .*: {old} "):
        parse("full_map", method, None, {old: True}, "q")


@pytest.mark.parametrize("formulation", ["markov_network", "network_flow"])
def test_solver_output_applies_to_every_formulation(formulation):
    given = dict(ip_formulation=formulation, solver_output=True)
    opts = parse("full_map", "integer_program", None, given, "q")
    assert opts.solver_output is True


@pytest.mark.parametrize("formulation", ["markov_network", "network_flow"])
def test_progress_applies_to_every_formulation(formulation):
    given = dict(ip_formulation=formulation, progress=True)
    assert parse("full_map", "integer_program", None, given, "q").progress is True


@pytest.mark.parametrize("method", ["viterbi", "mvr_viterbi"])
def test_methods_that_print_nothing_take_no_progress(method):
    with pytest.raises(TypeError, match="Unexpected options .*: progress"):
        parse("full_map", method, None, dict(progress=True), "q")
