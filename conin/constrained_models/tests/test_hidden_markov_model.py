from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel
import conin.examples.hidden_markov_model as tc
from conin.constraints.library import no_repeated_states
from conin.representations.matvec import MatVecHMMRepresentation
from conin.examples.tests.builders import in_family


class Test_Oracle_ConstrainedGraphicalModel:
    T = 25

    def test_construct_model(self):
        cpgm = in_family(tc.sticky_h0_count_hmm(), "oracle")

        assert cpgm.representation("oracle").hmm.start_vec.tolist() == [
            cpgm.model.start_probs[h] for h in cpgm.model.hidden_states
        ]

    def test_construct_model2(self):
        cpgm = in_family(tc.sticky_h0_count_hmm(), "oracle")

        _hmm = HiddenMarkovModel(
            start_probs=cpgm.model.start_probs,
            emission_probs=cpgm.model.emission_probs,
            transition_probs=cpgm.model.transition_probs,
        )
        _repn = ConstrainedGraphicalModel(_hmm).representation("oracle")

        assert _repn.hmm.start_vec.tolist() == [
            cpgm.model.start_probs[h] for h in cpgm.model.hidden_states
        ]

    def test_construct_model3(self):
        pgm = tc.deterministic_hmm()
        constraints = [no_repeated_states().to("oracle")]
        repn = ConstrainedGraphicalModel(pgm, constraints).representation("oracle")
        assert isinstance(repn.hmm, MatVecHMMRepresentation)
        assert (
            repn.hmm.transition_mat.tolist()
            == pgm.representation("matvec").transition_mat.tolist()
        )
        assert len(repn.constraints) == 1

    def test_internal_is_feasible(self):
        cpgm = in_family(tc.sticky_h0_count_hmm(), "oracle")
        assert len(cpgm.constraints) == 1

        fail_seq1 = [0, 0, 0, 0, 0, 0, 0, 0, 0]
        pass_seq = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        fail_seq2 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

        assert not cpgm.representation("oracle").is_feasible(fail_seq1)
        assert cpgm.representation("oracle").is_feasible(pass_seq)
        assert not cpgm.representation("oracle").is_feasible(fail_seq2)


# ---------------------------------------------------------------------
# Ported from the deleted hidden_markov_model/tests/test_application_chmm.py
# (the Num_Zeros HMMApplication), on ConstrainedGraphicalModel.
# ---------------------------------------------------------------------
