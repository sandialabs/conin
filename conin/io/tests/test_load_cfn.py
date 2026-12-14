import math
import os.path

import pytest

from conin.io import load_model, load_cfn
from conin.exceptions import ModelFileError
from conin.constraints import Toulbar2Constraint
from conin.graphical_models import DiscreteMarkovNetwork
from conin.constrained_models import ConstrainedGraphicalModel

cwd = os.path.dirname(__file__)


def factor_values(pgm):
    return {tuple(f.nodes): f.values for f in pgm.factors}


#
# Parsing
#


def test_small_cfn():
    pgm = load_model(os.path.join(cwd, "small.cfn"))
    assert isinstance(pgm, DiscreteMarkovNetwork)
    assert pgm.nodes == ["a", "b"]
    assert pgm.states == {"a": [0, 1], "b": ["lo", "mid", "hi"]}

    values = factor_values(pgm)
    assert set(values) == {("a", "b"), ("b",), ("a",)}

    # Full table, costs shifted so the minimum cost (0) has value 1
    f1 = values["a", "b"]
    assert f1[0, "lo"] == pytest.approx(math.exp(-0.5))
    assert f1[0, "mid"] == pytest.approx(math.exp(-1.25))
    assert f1[0, "hi"] == pytest.approx(1.0)
    assert f1[1, "lo"] == pytest.approx(math.exp(-2))
    assert f1[1, "mid"] == pytest.approx(math.exp(-3.5))
    # Cost 10 violates the upper bound of 10, so the entry is forbidden
    assert f1[1, "hi"] == 0.0

    # Sparse table with a value name
    f2 = values["b",]
    assert f2["lo"] == pytest.approx(math.exp(-0.65))
    assert f2["mid"] == pytest.approx(math.exp(-0.65))
    assert f2["hi"] == pytest.approx(1.0)

    # Scope given by variable index
    f3 = values["a",]
    assert f3[0] == pytest.approx(math.exp(-0.3))
    assert f3[1] == pytest.approx(1.0)


def test_relaxed_syntax():
    pgm = load_cfn(string="""
# A comment
{ problem { name t2 mustbe <5 }
  variables { x [a b] y 2 }
  functions { f { scope [x y] costs [0 1 2 5] } }
}
""")
    assert pgm.states == {"x": ["a", "b"], "y": [0, 1]}
    f = factor_values(pgm)["x", "y"]
    assert f["a", 0] == pytest.approx(1.0)
    assert f["a", 1] == pytest.approx(math.exp(-1))
    assert f["b", 0] == pytest.approx(math.exp(-2))
    assert f["b", 1] == 0.0


def test_quoted_punctuation_in_value_names():
    pgm = load_cfn(string="""{"problem":{"name":"p","mustbe":"<10"},
        "variables":{"x":["{","]"]},
        "functions":{"f":{"scope":["x"],"defaultcost":0,"costs":["]",1]}}}""")
    assert pgm.states == {"x": ["{", "]"]}
    assert factor_values(pgm)["x",] == {"{": 1.0, "]": pytest.approx(math.exp(-1))}


def test_function_list_and_unused_variable():
    pgm = load_cfn(string="""{"problem":{"name":"p","mustbe":"<10"},
        "variables":{"x":2, "u":3},
        "functions":[{"scope":["x"],"costs":[1,0]}]}""")
    values = factor_values(pgm)
    assert values["x",] == {0: pytest.approx(math.exp(-1)), 1: 1.0}
    assert values["u",] == {0: 1.0, 1: 1.0, 2: 1.0}


def test_maximization():
    pgm = load_cfn(string="""{"problem":{"name":"p","mustbe":">-50"},
        "variables":{"x":3},
        "functions":{"f":{"scope":["x"],"costs":[1,7,3]}}}""")
    f = factor_values(pgm)["x",]
    assert f[1] == pytest.approx(1.0)
    assert f[0] == pytest.approx(math.exp(-6))
    assert f[2] == pytest.approx(math.exp(-4))


def test_negative_costs_and_bound():
    # The bound applies to the total cost: x=0 has cost 60 >= 50 alone, but
    # the minimum total cost is -30 + 1 = -29, so 60 - 1 + (-29) = 30 < 50.
    pgm = load_cfn(string="""{"problem":{"name":"p","mustbe":"<50"},
        "variables":{"x":2, "y":2},
        "functions":{"f":{"scope":["x"],"costs":[60,1]},
                     "g":{"scope":["y"],"costs":[-30,-30]}}}""")
    f = factor_values(pgm)["x",]
    assert f[0] == pytest.approx(math.exp(-59))
    assert f[1] == pytest.approx(1.0)


def test_cost_scale():
    pgm = load_cfn(
        string="""{"problem":{"name":"p","mustbe":"<100"},
        "variables":{"x":2},
        "functions":{"f":{"scope":["x"],"costs":[0,20]}}}""",
        cost_scale=10,
    )
    assert factor_values(pgm)["x",][1] == pytest.approx(math.exp(-2))


def test_cancer_cfn_without_cost_scale_warns():
    with pytest.warns(UserWarning, match="cost_scale"):
        load_model(os.path.join(cwd, "cancer_mn.cfn"))


#
# Global cost functions
#

KNAPSACK_TEMPLATE = """{"problem":{"name":"p","mustbe":"<1000"},
 "variables":{"w":2, "x":["a","b","c"], "y":3},
 "functions":{"fx":{"scope":["x"],"costs":[0,3,6]},
              "fy":{"scope":["y"],"costs":[0,3,6]},
              "k":{"scope":%s,"type":"%s","params":%s}}}"""


def test_abc_constrained_cfn():
    pgm = load_model(os.path.join(cwd, "abc_constrained.cfn"))
    assert isinstance(pgm, ConstrainedGraphicalModel)
    assert isinstance(pgm.model, DiscreteMarkovNetwork)

    # The unconstrained model
    assert isinstance(pgm.model, DiscreteMarkovNetwork)
    assert pgm.nodes == ["A", "B", "C"]
    assert set(factor_values(pgm.model)) == {("A", "B"), ("B", "C"), ("A", "C"), ("A",)}

    # The constraints are Toulbar2 constraints with a portable description
    assert len(pgm.constraints) == 3
    for i, con in enumerate(pgm.constraints):
        assert isinstance(con, Toulbar2Constraint)
        assert con.name == "F_0_1_2"
        assert con.cfn_type == "knapsackv"
        assert con.scope == ["A", "B", "C"]
        assert con.terms == [("A", f"s{i}", -1), ("B", f"s{i}", -1), ("C", f"s{i}", -1)]
        assert con.operator == ">="
        assert con.rhs == -1


def test_knapsackv_variable_names_and_indices():
    # weightedvalues refer to variables by name or by their index in the
    # problem's variable list (not the function scope).
    for weightedvalues in ['[["x",2,1],["y",1,1]]', "[[1,2,1],[2,1,1]]"]:
        pgm = load_cfn(
            string=KNAPSACK_TEMPLATE
            % (
                '["x","y"]',
                "knapsackv",
                '{"capacity":1,"weightedvalues":%s}' % weightedvalues,
            )
        )
        (con,) = pgm.constraints
        assert con.terms == [("x", "c", 1), ("y", 1, 1)]
        assert con.rhs == 1


def test_knapsack_boolean():
    pgm = load_cfn(string="""{"problem":{"name":"p","mustbe":"<1000"},
        "variables":{"x":["no","yes"], "y":2},
        "functions":{"k":{"scope":["x","y"],"type":"knapsack",
                          "params":{"capacity":3,"weights":[1,2]}}}}""")
    (con,) = pgm.constraints
    assert con.cfn_type == "knapsack"
    assert con.terms == [("x", "yes", 1), ("y", 1, 2)]
    assert con.rhs == 3
    # Variables that only appear in constraints get uniform factors
    assert factor_values(pgm.model) == {
        ("x",): {"no": 1.0, "yes": 1.0},
        ("y",): {0: 1.0, 1: 1.0},
    }


def test_knapsack_non_boolean_error():
    with pytest.raises(NotImplementedError, match="Boolean"):
        load_cfn(
            string=KNAPSACK_TEMPLATE
            % ('["x","y"]', "knapsack", '{"capacity":1,"weights":[1,1]}')
        )


@pytest.mark.parametrize(
    "ftype,params,match",
    [
        (
            "salldiff",
            '{"metric":"var","cost":10}',
            "global cost function type 'salldiff'",
        ),
        (
            "knapsackv",
            '{"capacity":1,"weightedvalues":[[1,2,1]],"Nbconstr":1}',
            r"parameters \['Nbconstr', 'capacity', 'weightedvalues'\], but only",
        ),
    ],
)
def test_unsupported_global_cost_function_error(ftype, params, match):
    with pytest.raises(NotImplementedError, match=match):
        load_cfn(string=KNAPSACK_TEMPLATE % ('["x","y"]', ftype, params))


#
# Errors
#


@pytest.mark.parametrize(
    "text, match",
    [
        # Wrong table size
        (
            """{"problem":{"name":"p","mustbe":"<3"},"variables":{"x":2},
               "functions":{"f":{"scope":["x"],"costs":[0,1,2]}}}""",
            "has 3 costs but 2 were expected",
        ),
        # Unknown variable
        (
            """{"problem":{"name":"p","mustbe":"<3"},"variables":{"x":2},
               "functions":{"f":{"scope":["z"],"costs":[0,1]}}}""",
            "Unknown variable z in CFN function f",
        ),
        # Unknown value name
        (
            """{"problem":{"name":"p","mustbe":"<3"},"variables":{"x":["a","b"]},
               "functions":{"f":{"scope":["x"],"defaultcost":0,"costs":["c",1]}}}""",
            "Unknown value 'c' for CFN variable x",
        ),
        # Bad mustbe
        (
            """{"problem":{"name":"p","mustbe":"=3"},"variables":{"x":2},
               "functions":{"f":{"scope":["x"],"costs":[0,1]}}}""",
            "Unexpected CFN 'mustbe' value: '=3'",
        ),
        # Unterminated
        (
            """{"problem":{"name":"p","mustbe":"<3"},"variables":{"x":2""",
            "Unexpected end of CFN file",
        ),
    ],
)
def test_parse_errors(text, match):
    with pytest.raises(ModelFileError, match=match):
        load_cfn(string=text)


#
# Agreement with Toulbar2
#
