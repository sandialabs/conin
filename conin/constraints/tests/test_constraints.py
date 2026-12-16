import pytest

from conin.exceptions import InvalidInputError
from conin.constraints import OracleConstraint, oracle_constraint_fn
from conin.constraints.oracle.constraint import oracle_accepts


def _d(seq):
    """Convert a list to a dict with integer indices as keys."""
    return {i: v for i, v in enumerate(seq)}


@pytest.fixture
def constraint():
    @oracle_constraint_fn(name="Test")
    def num_zeros_eq_five(states):
        return sum(1 for v in states.values() if v == 0) == 5

    return num_zeros_eq_five


class Test_Constraints:
    true_seq = _d([0, 1, 0, 2, 3, 0, 0, 5, 0])
    false_seq1 = _d([0, 0, 0, 3, 3, 0, 0, 0])
    false_seq2 = _d([1, 1, 2, 3, 0, 0, 0])
    false_seq3 = _d([])

    def test_call_no_func(self):
        with pytest.raises(InvalidInputError):
            _constraint = OracleConstraint(name="No function")
            assert _constraint.name == "No function"
            _constraint(self.true_seq)

    def test_oracle_accepts_passes_data_to_two_argument_functions(self):
        c = OracleConstraint(func=lambda states, data: states[0] == data)
        assert c.num_args == 2
        assert oracle_accepts(c, {0: "a"}, "a")
        assert not oracle_accepts(c, {0: "a"}, "b")

    def test_oracle_accepts_ignores_data_for_one_argument_functions(self, constraint):
        assert constraint.num_args == 1
        assert oracle_accepts(constraint, self.true_seq, "unused")
        assert not oracle_accepts(constraint, self.false_seq1, "unused")

    def test_name(self, constraint):
        assert constraint.name == "Test"

    def test_no_name(self):
        _constraint = OracleConstraint()
        assert _constraint.name == "Unnamed constraint"

    def test_call(self, constraint):
        assert constraint(self.true_seq)
        assert not constraint(self.false_seq1)
        assert not constraint(self.false_seq2)
        assert not constraint(self.false_seq3)

    def test_name_automate(self):
        @oracle_constraint_fn()
        def num_zeros_eq_five(states):
            return sum(1 for v in states.values() if v == 0) == 5  # pragma no cover

        assert num_zeros_eq_five.name == "num_zeros_eq_five"
