from conin.constrained_models import ConstrainedGraphicalModel
from conin.graphical_models import HiddenMarkovModel
import conin.examples.hidden_markov_model as tc
import conin.constraints.oracle.library as oc
from conin.representations.matvec import MatVecHMMRepresentation


class Test_Oracle_ConstrainedGraphicalModel:
    T = 25

    def test_construct_model(self):
        cpgm = tc.create_chmm1_oracle()

        assert cpgm.representation("oracle").hmm.start_vec.tolist() == [
            cpgm.model.start_probs[h] for h in cpgm.model.hidden_states
        ]

    def test_construct_model2(self):
        cpgm = tc.create_chmm1_oracle()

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
        pgm = tc.create_hmm0()
        constraints = [oc.all_diff_constraint]
        repn = ConstrainedGraphicalModel(pgm, constraints).representation("oracle")
        assert isinstance(repn.hmm, MatVecHMMRepresentation)
        assert (
            repn.hmm.transition_mat.tolist()
            == pgm.representation("matvec").transition_mat.tolist()
        )
        assert len(repn.constraints) == 1

    def test_internal_is_feasible(self):
        cpgm = tc.create_chmm1_oracle()
        assert len(cpgm.constraints) == 2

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
