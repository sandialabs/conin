Conin CHANGELOG
===============

-------------------------------------------------------------------------------
Conin 2.0
-------------------------------------------------------------------------------

Conin 2.0 reorganises the package. Unconstrained models, constraints,
constrained models, backend representations and algorithms now live in
separate packages, and every inference method is reached through one
dispatch. Old import paths were removed without compatibility aliases; the
table below lists the moves.

Highlights

- Unconstrained graphical models are immutable and live in
  conin.graphical_models; constrained models are immutable
  (model, constraints) pairs in conin.constrained_models.
- Backend representations (conin.representations) are built on demand with
  cmodel.representation(kind); a registry decides which constraint families
  each model type accepts.
- map_query normalises every model (bare or constrained) and dispatches on
  the representation, for every method; new method="mvr_viterbi".
- map_query is the one public MAP function: the per-algorithm functions
  (viterbi, a_star, lp_inference, ...) are now its methods only.
- Variable elimination is CONIN's own (numpy, in log space), so
  map_query(method="variable_elimination") and log_probability_query no
  longer need pgmpy. BIF files are read and written by CONIN's own
  conin.io.bif. pgmpy is used only by the model converters of
  conin.util.pgmpy, which nothing else in CONIN uses; the algorithms take
  CONIN models only.
- pandas is no longer a dependency (CONIN did not use it; the MVR notebooks
  print their tables without it). environment.yml and dev_environment.yml
  now install ovld, a required dependency they were missing.
- New conin.algorithms.scoring.log_probability_query: marginal and conditional
  log-probabilities, also under constraints.
- New RecursiveConstraint for recursive A*; map_query(method="a_star") uses it.
- Algorithms are organised by backend under conin.algorithms.inference,
  conin.algorithms.learning and conin.algorithms.sampling (the MVR
  satisfaction queries in conin.algorithms.other_queries), with scoring in
  conin.algorithms.scoring and the feasibility checks in
  conin.algorithms.feasibility; the torch MVR code no longer loads with
  import conin.
- The top-level conin package exports the everyday API (conin.__all__): the
  model and constrained model classes, the constraint helpers, map_query,
  log_probability_query, log_probability, log_potential, is_feasible,
  load_model, save_model and the exceptions, so
  "from conin import HiddenMarkovModel, map_query" works. The docs and
  notebooks import from conin.
- import conin is several times faster: it no longer imports pgmpy (and
  with it torch, scikit-learn and pandas) or looks for a MIP solver. pgmpy
  is imported the first time a pgmpy converter is called.
- Random models are generated in one place, conin.graphical_models
  (module random_models): random_mn, random_bn, random_dbn and random_hmm,
  each with keyword arguments and rng=. The sizes (num_nodes, num_states,
  num_factors) are required; max_vars and max_parents default to None (no
  bound).
- The conin.examples builders return the model (no Munch, no solutions),
  have the model type in their name, and build each constrained example in
  one builder that takes family= (conin.examples.families(builder) lists
  them): "library" (the default) gives the model a ready-made constraint of
  conin.constraints.library, which every method uses, and "pyomo" and
  "toulbar2" write the constraint by hand for those backends. The tests
  write the library constraint in one form with
  conin.examples.tests.builders.in_family(model, family).
- New conin.constraints.library: ready-made constraints written once for
  every constraint family that can state them, with names that say what
  they constrain and keyword-only options. On a sequence: state_count(s,
  at_least=, at_most=, exactly=), state_occurs, state_never_occurs,
  state_at_time(s, time_step=), final_state_is, forbid_transition(
  from_state=, to_state=), occurs_in_window and occurs_only_in_window(s,
  start=, end=; end exclusive), never_occurs_after(s, after_first=),
  occurs_before(s, before_first=), occurs_after(s, after_first=),
  no_repeated_states, states_in_contiguous_blocks. On any nodes:
  count_nodes_in_state, all_different(nodes=, states=), all_equal.
  Constrained models take them as they are (see below), and
  constraint.to(family) writes one in "oracle", "factor_oracle",
  "recursive", "mvr" or "smoek" (which also serves the pyomo and toulbar2
  methods). conin.constraints.And, Or, Xor, Not and Implies combine them
  in every family the parts share. It replaces conin.constraints.oracle.library, which is removed (see the
  table).
- New conin.constraints.And, Or, Xor (exactly one), Not and
  Implies(condition, consequence) combine constraints of one family into
  a constraint of that family, for every family; combinations nest. Pyomo
  and smoek constraints become Pyomo disjunctions with automatic big-M
  constants (gdp.bigm), so integer_program and toulbar2 solve them, and
  variable elimination and A* evaluate smoek combinations. Not of a
  pyomo or smoek constraint needs integer coefficients and no variables of
  its own. Toulbar2 constraints take only And. Pyomo and smoek
  constraints can be mixed in one combination, which is a pyomo constraint.
  The library's combinators (all_of, any_of, exactly_one_of, negate,
  implies, and the &, |, ^, ~ operators on library constraints) are
  replaced by these functions, which take library constraints too.
- ConstrainedGraphicalModel takes library constraints as they are (family
  "library"): each representation writes them in the first family of
  conin.constraints.library.base.FAMILY_PREFERENCE (mvr, recursive, oracle,
  factor_oracle, smoek) that it accepts, so one model works with every
  method that can solve its constraints.
  And, Or, Xor, Not and Implies also take library constraints mixed with
  constraints of a family, and write them in that family. The docs and
  notebooks use library constraints directly; .to(family) is only needed to
  choose a form explicitly.
- New conin.constraints.smoek_to_pyomo(constraint) writes a smoek
  constraint (or combination) as a pyomo constraint.
- PyomoConstraint and SmoekConstraint take logic=(op, parts), set by the
  combinations; the toulbar2 translation of smoek constraints names the
  variables they declare by their full Pyomo name.
- pgmax, pomegranate and pyagrum support is removed.
- Tests that need a MIP solver are marked mip (needs_mip in
  conin.tests.optional; conftest.py skips them without a solver and fails
  an unmarked test that skips for want of one). CI's mip-solver-tests job
  runs only those with GLPK (pytest -m mip) and drops its HiGHS run, which
  repeated the tests job; the no-solver run still runs the whole suite.
- CONIN has type hints, and a py.typed marker, so type checkers and editors
  see its signatures; CI checks them with mypy. TimeExpression is an
  abstract base class, and the parameter of Util.normalize_dictionary and
  Util.normalize_2d_dictionary is named values (it was dict).
- conin declares that it needs Python 3.11 or later (requires-python; its
  smoek dependency already did), and its classifiers list 3.11 to 3.14,
  the versions CI tests (they listed 3.10 and not 3.14).
- One error policy for the whole package (see conin.exceptions):
  InvalidInputError, now a ValueError, for invalid argument values;
  TypeError for an argument of the wrong model class or a wrong call;
  ImportError for a missing optional dependency; NotImplementedError for
  valid input that CONIN does not support; RuntimeError for a failed
  computation.

Migration table (old -> new)

  conin.markov_network, conin.bayesian_network,
  conin.dynamic_bayesian_network, conin.hidden_markov_model (models)
                                    -> conin.graphical_models
  Constrained* classes              -> conin.constrained_models
                                       .ConstrainedGraphicalModel (one class
                                       for every model type)
  */examples.py                     -> conin.examples.{markov_network,
                                       bayesian_network,
                                       dynamic_bayesian_network,
                                       hidden_markov_model}
  *_conin examples (e.g. ABC_conin, wide_BN_constrained1_conin_pyomo)
                                    -> see the next entry
  example builders returning Munch(pgm=..., solutions=[...])
                                    -> builders returning the model, named
                                       <example>_<mn|bn|dbn|hmm>; the
                                       constrained ones take family=
                                       (e.g. ABC -> abc_mn(),
                                       ABC_constrained_pyomo ->
                                       abc_all_different_mn(family="pyomo"),
                                       create_hmm1 -> sticky_hmm(),
                                       create_chmm1_oracle ->
                                       sticky_h0_count_hmm(family="oracle")).
                                       The MAP solutions are in the
                                       builders' docstrings; the full list
                                       of names is in doc/sphinx/examples.rst
  ExpressionVariable (DBN time index)
                                    -> conin.graphical_models.TimeIndex
  ConstraintFunctor                 -> conin.constraints.Constraint
  algebraic_constraint_fn, AlgebraicConstraint, family "algebraic",
  conin.constraints.algebraic, *_algebraic* examples
                                    -> smoek_constraint_fn, SmoekConstraint,
                                       family "smoek", conin.constraints.smoek,
                                       *_smoek* examples
  conin.constraints.oracle (library: all_diff, citation, ...),
  conin.constraints.oracle.library  -> conin.constraints.library; call
                                       .to("oracle") for an OracleConstraint:
    all_diff_constraint             -> no_repeated_states()
    citation_constraint             -> states_in_contiguous_blocks()
    has_minimum_number_of_occurrences_constraint(val=v, count=n)
                                    -> state_count(v, at_least=n)
    has_maximum_number_of_occurrences_constraint(val=v, count=n)
                                    -> state_count(v, at_most=n)
    has_exact_number_of_occurrences_constraint(val=v, count=n)
                                    -> state_count(v, exactly=n)
    appears_at_least_once_constraint(v), does_not_occur_constraint(v)
                                    -> state_occurs(v), state_never_occurs(v)
    fix_final_state_constraint(v)   -> final_state_is(v)
    always_appears_before_constraint(a, b)
                                    -> never_occurs_after(a, after_first=b)
    always_appears_after_constraint(a, b)
                                    -> never_occurs_after(b, after_first=a)
    appears_at_least_once_before_constraint(a, b)
                                    -> occurs_before(a, before_first=b)
    appears_at_least_once_after_constraint(a, b)
                                    -> occurs_after(a, after_first=b)
    occurs_at_least_once_in_time_frame_constraint(v, lower_t=l, upper_t=u)
                                    -> occurs_in_window(v, start=l, end=u)
    occurs_only_in_time_frame_constraint(v, lower_t=l, upper_t=u)
                                    -> occurs_only_in_window(v, start=l,
                                       end=u - 1); the old one forbade v at
                                       step u - 1 and, without upper_t, at
                                       the last step; end is exclusive
    and_constraints, or_constraints, xor_constraints, not_constraint
                                    -> conin.constraints.And, Or, Xor,
                                       Not (on constraints of any family)
  OracleConstraint(nodes=...)       -> conin.constraints.FactorOracleConstraint
  conin.examples.markov_network.random_markov_network(seed, N, M, k, ...)
                                    -> conin.graphical_models.random_mn(
                                       num_nodes=, num_factors=,
                                       num_states=, ..., rng=)
  conin.algorithms.mvr (namespace of the MVR algorithms)
                                    -> their packages:
                                       conin.algorithms.inference.mvr
                                       (mvr_marginal_map; MVR Viterbi is
                                       map_query(method="mvr_viterbi")),
                                       .other_queries.mvr
                                       (mvr_satisfaction_probability,
                                       mvr_satisfaction_time),
                                       .sampling.mvr (mvr_sample,
                                       mvr_stopped_sample), .learning.mvr
                                       (mvr_forward_backward); the MVR
                                       learners are learn() methods
  data.hmm.T (time steps in the data of HMM constraint functions)
                                    -> data.T (as for DBNs)
  conin.constraints.factor_oracle   -> conin.constraints.oracle
  hidden_markov_model.mvr, mvr_constraints, mvr_operators, conin.operators,
  mvr_formula                       -> conin.constraints.mvr (base, primitives,
                                       operators, formula)
  CHMM, Oracle_CHMM, MVR_CHMM, PyomoAlgebraic_CHMM, Algebraic_CHMM,
  initialize_chmm(), chmm.chmm      -> ConstrainedGraphicalModel(hmm,
                                       constraints, data=...) and
                                       cmodel.representation(kind)
  chmm.chmm.constraints (MVRs)      -> cmodel.representation("mvr").mvrs
  HMM_MatVecRepn, hmm.repn, hmm.initialize(), initialize=True
                                    -> hmm.representation("matvec")
  hmm.generate_hidden(T) etc.       -> conin.algorithms.sampling.unconstrained
                                       .generate_hidden(hmm, T) etc.
  chmm.generate_hidden(T)           -> conin.algorithms.sampling.oracle
                                       .rejection_sample_hidden(chmm, T)
  chmm.is_feasible(seq), chmm.partial_is_feasible(T=T, seq=seq)
                                    -> conin.algorithms.feasibility
                                       .is_feasible(chmm, seq),
                                       .partial_is_feasible(chmm, T=T, seq=seq)
  conin.sampling.dbn.DBNSampler     -> conin.algorithms.sampling.unconstrained
                                       .DBNSampler
  viterbi(observed=o, hmm=h)        -> map_query(h, method="viterbi",
                                       evidence=o)
  a_star(observed=o, hmm=h, ...)    -> map_query(h, method="a_star",
                                       evidence=o, ...)
  recursive_a_star(hmm_app=h, observed=o, ...)
                                    -> map_query(h, method="a_star",
                                       evidence=o, ...) (with
                                       RecursiveConstraints)
  HMMApplication                    -> ConstrainedGraphicalModel with
                                       RecursiveConstraint or data=...
  supervised_learning, add_unknowns, convert_to_simulations
                                    -> conin.algorithms.learning
                                       (supervised_learning also conin)
  map_query(..., tee=b)             -> map_query(..., solver_output=b)
  map_query(..., quiet=b)           -> map_query(...,
                                       solver_output=not b)
  map_query(..., method="toulbar2", verbose=v)
                                    -> map_query(..., method="toulbar2",
                                       solver_output=v >= 0)
  map_query(..., debug=b), map_query(..., timing=b)
                                    -> map_query(..., progress=b)
  load_model(f, quiet=b), save_model(m, f, quiet=b)
                                    -> load_model(f, progress=not b),
                                       save_model(m, f, progress=not b)
  save_uai(m, f, quiet=b)           -> save_uai(m, f)
  load_uai(f, verbose=b)            -> load_uai(f)
  create_dbn_from_hmm(h, debug=b)   -> create_dbn_from_hmm(h)
  inference.viterbi_mvr(m, o, time_horizon=T)
                                    -> map_query(m, method="mvr_viterbi",
                                       evidence=o, stop=T - 1) (a stop past
                                       the observations needs them as a
                                       {time: label} dict)
  inference.marginal_map_mvr        -> conin.algorithms.inference.mvr
                                       .mvr_marginal_map
  other_queries.sat_prob_mvr, other_queries.sat_time_mvr
                                    -> conin.algorithms.other_queries.mvr
                                       (mvr_satisfaction_probability,
                                       mvr_satisfaction_time)
  learning.baum_welch_mvr(m, obs, max_iter=n, tol=t, verbose=v),
  learning.mvr.mvr_baum_welch(...)  -> learn(m, obs, method="mvr_baum_welch",
                                       max_iterations=n, tolerance=t,
                                       progress=v)
  learning.generalized_em_mvr, learning.mvr.mvr_generalized_em(...,
  inner_max_iter=k, inner_tol=u)    -> learn(m, obs,
                                       method="mvr_generalized_em",
                                       inner_max_iterations=k,
                                       inner_tolerance=u) (and as above)
  learning.mcem(app=m, observed=o, hidden_states=..., observable_states=...,
  convergence_tolerance=t)          -> learn(m, [o], method="mcem",
                                       tolerance=t) (the states come from
                                       the model)
  results.model of a learner        -> results.model.model when the model
                                       was a ConstrainedGraphicalModel
                                       (results.model keeps its constraints)
  sampling.ffbs_mvr, sampling.stopped_sampling_mvr
                                    -> conin.algorithms.sampling.mvr
                                       (mvr_sample, mvr_stopped_sample)
  hidden_markov_model lp_inference/ip_inference(hmm=h, observed=o, ...)
                                    -> map_query(h, method="integer_program",
                                       ip_formulation="network_flow",
                                       evidence=o, ...) (the LP without
                                       constraints, else the IP)
  inference_pyomo_map_query_{MN,BN,DDBN,HMM}(pgm=m, ...)
                                    -> map_query(m, method="integer_program",
                                       ...)
  inference_toulbar2_map_query_{MN,BN,DDBN,HMM}(pgm=m, ...)
                                    -> map_query(m, method="toulbar2", ...)
  inference_variable_elimination_map_query_{MN,BN,DDBN,HMM}(pgm=m, ...)
                                    -> map_query(m,
                                       method="variable_elimination", ...)
  VariableElimination (VE dispatch) -> map_query(m,
                                       method="variable_elimination")
  create_pyomo_map_query_model_*    -> cmodel.representation("pyomo", ...)
                                       .create_model(...)
  create_toulbar2_map_query_model_* -> cmodel.representation("toulbar2", ...)
                                       .create_model(...)
  conin.markov_network.factor_repn  -> conin.representations.pyomo.factor_repn
                                       .extract
  PyomoVarWrapper, add_c5_constraints, C5LazyCutGenerator, ...
                                    -> conin.representations.pyomo
                                       (.factor_repn.common; the constraint
                                       appliers in .constraints)
  Toulbar2VarWrapper, add_toulbar2_constraints, ...
                                    -> conin.representations.toulbar2(.common)
  conin.common.load_model/save_model, conin.common.conin.* loaders/savers
                                    -> conin.io (load_model, save_model,
                                       uai, cfn, bif)
  conin.common.pgmpy.convert_pgmpy_to_conin
                                    -> conin.util.pgmpy.convert_pgmpy_to_conin
  conin.common.pgmpy.MapCPD, is_polytree (pgmpy models), *_pgmpy examples
                                    -> removed
  log_probability, log_potential    -> conin.algorithms.scoring
  MAP solution keys: hidden         -> states
                     log_likelihood, log_factor_sum
                                    -> log_potential (the same score for
                                       every method)
                     primal_bound, log_factor_sum (objective)
                                    -> solver_objective
  MAP result keys: observed         -> removed (the observations passed in)
  recursive_a_star knowledge_state_times, objective_values
                                    -> removed (use solutions[i].log_potential)
  conin.io.load_conin_model_from_uai, save_model_uai,
  load_conin_model_from_cfn         -> conin.io.load_uai, save_uai, load_cfn
  create_MN_pyomo_map_query_model_from_factorial_repn
                                    -> private (_create_pyomo_map_query_model);
                                       use cmodel.representation("pyomo")
                                       .create_model()
  conin.inference.methods           -> conin.representations.methods

Models

- The unconstrained model classes (HiddenMarkovModel, DiscreteBayesianNetwork,
  DiscreteMarkovNetwork, DynamicDiscreteBayesianNetwork, DiscreteCPD,
  DiscreteFactor) are immutable after construction. States, CPDs and factors
  are passed to the constructors; add_cpd/add_factor are replaced by the
  non-mutating with_cpd/with_factor. HiddenMarkovModel.load_model is removed:
  pass the required, non-empty start_probs, transition_probs and
  emission_probs to the constructor (see below for the state order). DiscreteBayesianNetwork and
  DynamicDiscreteBayesianNetwork require a non-empty cpds argument and
  DiscreteMarkovNetwork a non-empty factors argument; a DBN also needs states
  or dynamic_states. Time-indexed DBN CPDs are written against an
  TimeIndex (conin.graphical_models) passed to the constructor as t.
  read_from_file is a classmethod returning a new instance; make_non_zero
  returns a new instance.
- The model constructors validate the model, as the HiddenMarkovModel
  constructor already did, so a model that exists is valid: DiscreteBayesianNetwork and DynamicDiscreteBayesianNetwork raise
  InvalidInputError for a node without a CPD, a distribution that does not
  sum to 1 or a cycle, and DiscreteMarkovNetwork for a node without a factor
  or a negative value. Incomplete models can no longer be built and
  completed with with_cpd/with_factor; pass every CPD or factor to the
  constructor. DynamicDiscreteBayesianNetwork.with_cpd is removed (a new
  node must be declared in the states, and a declared node without a CPD
  is not valid). DiscreteMarkovNetwork infers the states of nodes that are
  not in states from its dictionary-valued factors, as
  DiscreteBayesianNetwork does from its CPDs. check_model() is removed from
  the models and the constrained models (it could no longer fail); the UAI
  reader raises ModelFileError for an invalid model in the file (e.g. a
  distribution that does not sum to 1).
- The data of the MN, BN and DBN classes and of DiscreteFactor/DiscreteCPD
  is read-only: nodes, edges, states_of(node), the state lists in states and
  dynamic_states, factor and CPD values (also the nested CPD tables), factor
  nodes and CPD parents are FrozenList/FrozenDict (conin.util.frozen), list
  and dict subclasses whose mutating methods raise TypeError. They compare
  equal to and print like lists and dicts; copy them with list()/dict() to
  change them. The constructors copy their arguments, so changing the lists
  and dicts passed in no longer changes the model. states, dynamic_states,
  factors and cpds still return new dicts and lists. Before, e.g.
  mn.nodes.append(x) or mn.factors[0].values[key] = v silently changed the
  model. dbn.t cannot be reassigned. The inferred edges of a Markov network
  (and the edges of a Bayesian network) are computed at construction.
- HiddenMarkovModel checks its probabilities at construction (nonnegative,
  rows summing to 1) and raises InvalidInputError; before, they were checked
  only when the numeric representation was first built.
- HMM_MatVecRepn, HiddenMarkovModel.repn, initialize() and the initialize=
  argument are removed. The parameters as read-only float64 NumPy arrays on
  internal indices (plus their logarithms) are hmm.representation("matvec"),
  a MatVecHMMRepresentation.
- HiddenMarkovModel has no index view: start_vec, transition_mat,
  emission_mat, hidden_to_internal and observed_to_internal moved to the
  "matvec" representation (repn = hmm.representation("matvec");
  repn.start_vec, repn.hidden_to_internal, ...; the arrays are read-only
  float64 NumPy arrays, not lists), and hidden_to_external/
  observed_to_external are removed (use hidden_states/observable_states, the
  same lists). hidden_states and observable_states are read-only FrozenLists
  (no copy per access). Constraint functions still get
  data.hmm.hidden_to_internal.
- The "matvec" representation is the one place that converts between HMM
  state labels and indices: repn.hidden_states/observable_states (index ->
  label) and repn.hidden_to_internal/observable_to_internal (label -> index).
  The "mvr" representation aligns its MVRs to its .matvec, and the
  network-flow constraint data (data.hmm) also has hidden_states.
- HiddenMarkovModel's observable labels are "observable" everywhere ("observed"
  is kept for sequences of observations): observed_states,
  num_observed_states and get_observable_states() are observable_states and
  num_observable_states; matvec's observed_to_internal is
  observable_to_internal; random_hmm(observed_states=) is
  random_hmm(observable_states=). Error messages say "observable state".
- HiddenMarkovModel(..., hidden_states=None, observable_states=None): the
  state order (and so the "matvec" indices) is the given lists, or the sorted
  labels by default. observable_states may list states that are never
  emitted, and labels that cannot be sorted work with an explicit order. A
  label in the probability tables that is not one of the given states, an
  empty list or duplicate labels raise InvalidInputError. random_hmm,
  supervised_learning, mcem, make_non_zero and the MVR learning algorithms
  keep the order they are given (random_hmm and supervised_learning sorted
  the labels before).
- start_probs, transition_probs and emission_probs are read-only properties
  (FrozenDicts with every entry, zeros included) replacing
  get_start_probs()/get_transition_probs()/get_emission_probs() (which
  returned new dicts); use dict(hmm.start_probs) for a copy to change.
  get_hidden_states(), is_valid_hidden_state(h), is_valid_observed_state(o)
  and to_dict() are removed (use hidden_states, h in hmm.hidden_states and
  o in hmm.observable_states).
- HiddenMarkovModel.log_probability(observed, hidden) is removed: use
  conin.algorithms.scoring.log_probability(hmm, hidden, observed=observed)
  (note the order), which returns -inf instead of raising ValueError for a
  zero-probability sequence. mcem scores its samples with it.
- HiddenMarkovModel has __eq__/__hash__ (same states in the same order and the
  same probabilities) and a short __repr__. The validation messages name the
  table and the state ("transition_probs from 'h0' must sum to 1, got 0.9",
  "must be nonnegative"; they said "must be positive floats").
- create_bn_from_dbn and the code unrolling DBNs and HMMs use the DBN's .t
  without changing it. create_bn_from_dbn unrolls one time step
  (stop == start); start must be 0 (InvalidInputError otherwise).

Constrained models

- One class, ConstrainedGraphicalModel(model, constraints=(), *, data=None),
  wraps every model type; ConstrainedDiscreteMarkovNetwork,
  ConstrainedDiscreteBayesianNetwork,
  ConstrainedDynamicDiscreteBayesianNetwork and ConstrainedHiddenMarkovModel
  are removed (no aliases). Its model_type is the model class the
  representation builders are registered under (the nearest one in
  type(model).__mro__), and code that depends on the model type checks
  cmodel.model. A model class without registered builders raises TypeError.
- Constrained models are immutable: no hmm=/pgm= keywords, no constraints
  setters, no add_constraint, and .constraints is a tuple. Use
  with_constraints/with_model to derive new ones, and
  ConstrainedGraphicalModel.ensure(model) (ensure(model, HiddenMarkovModel)
  to require an HMM) to wrap a bare model.
- .model replaces .pgm and .hidden_markov_model (no aliases).
- Constraints are immutable too, so a constrained model cannot be changed
  through its constraints: assigning or deleting an attribute of any
  Constraint (Pyomo, Toulbar2, smoek, oracle, factor oracle, recursive and
  MVR constraints, and the MVRs HomMVR/InhomMVR) raises AttributeError, and
  their lists and dicts (FactorOracleConstraint.nodes, an MVR's
  hidden_states, mediation_states, ini, upd, evl and time_range) are
  read-only copies. The MVR array representation (mvr.repn) is immutable as
  well. mvr.name can no longer be set: use mvr.with_name(name), which
  returns a renamed copy. mvr_timerange loses inplace= (it always returns a
  new MVR). The "mvr" representation no longer deep-copies prebuilt MVRs.
  OracleConstraint's default partial function is a module-level function,
  so oracle constraints can be pickled. Constraint subclasses must set their
  attributes in __init__ with self._set(name=value, ...).
- A single Constraint is accepted. Non-Constraint objects, a string and a
  wrong model type raise InvalidInputError at construction.
- Constraints of several families can be combined when one representation
  accepts all of them: "smoek" with "pyomo" for integer_program (both
  formulations), with "toulbar2" for toulbar2, with "factor_oracle" for
  variable_elimination, and with "oracle" for a_star (HMMs). The representation applies them family by family.
  Other combinations raise InvalidInputError at construction, with the
  combinations that work in the message, and map_query raises
  InvalidInputError for a method whose representation does not accept the
  combination. constraint_families is the sorted tuple of the families;
  is_feasible checks every family of a combination.
- initialize_chmm(), chmm.chmm, constraint_type and supported_families are
  removed. constraint_family is the constraints' family ("oracle_with_nodes"
  is now "factor_oracle"), or None without constraints or for a combination
  of families. The accepted families come from the representation
  registry: MN, BN and DBN accept "pyomo", "toulbar2", "smoek" and
  "factor_oracle" (they now refuse "oracle", "mvr" and "recursive"); HMMs
  also accept "oracle", "recursive" and "mvr".
- The constrained model's data reaches the constraint functions on every
  backend, as a shallow copy with the backend's fields (T, hmm, start, stop,
  variables, evidence, ...) set. The time fields are the same for every
  backend and for is_feasible: start, stop and T for both DBNs and HMMs,
  plus hmm = Munch(hidden_to_internal) for an HMM (the variable elimination,
  oracle and is_feasible data had only T or hmm.T, and network flow no
  start/stop). An HMM constraint loops over data.T, as a DBN constraint
  does; data.hmm.T is gone (no alias), and the network-flow index sets other
  than T stay in data.hmm.
- The feasibility checks are functions, not methods:
  conin.algorithms.feasibility.is_feasible(cmodel, assignment) for every
  constrained model (and observed= for an HMM), and
  partial_is_feasible(cmodel, T=, seq=) for constrained HMMs only (other
  models raise TypeError). is_feasible checks oracle, factor-oracle,
  smoek, recursive and MVR constraints (pyomo/toulbar2 raise
  NotImplementedError); for an HMM it accepts a dict keyed by time.
- cmodel.nodes is a property, and cmodel.states_of(node) delegates to the
  model.
- The constrained HMM's generate_hidden/generate_observed/
  generate_observed_from_hidden are removed (see Sampling).

Constraints

- ConstraintFunctor is renamed Constraint (no alias) and no longer requires
  __call__. Each constraint class has a family.
- OracleConstraint is a predicate on {key: state} (optional partial_func for
  A* pruning); OracleConstraint(nodes=...) becomes FactorOracleConstraint,
  whose call evaluates the predicate (it no longer materialises a factor).
  oracle_constraint_fn still returns the right class, and takes the partial
  check as partial=. The "all-nodes" materialisation mode is removed.
- The decorators smoek_constraint_fn, pyomo_constraint_fn,
  toulbar2_constraint_fn, oracle_constraint_fn and mvr_constraint_fn can be
  used without parentheses (@smoek_constraint_fn) as well as with options
  (@smoek_constraint_fn(name=...)); an option passed by position raises
  TypeError.
- New RecursiveConstraint(initial=, update=, feasible=, feasible_partial=)
  for recursive A*.
- The oracle library moves to conin.constraints.oracle.library and is no
  longer star-exported from conin.constraints. The partial functions of
  occurs_only_in_time_frame_constraint and
  occurs_at_least_once_in_time_frame_constraint no longer reject completable
  prefixes.
- The misspelt "occurences" names are spelt "occurrences":
  has_minimum_number_of_occurrences(_constraint),
  has_maximum_number_of_occurrences(_constraint) and
  has_exact_number_of_occurrences_constraint (no aliases).
- The MVR modules move to conin.constraints.mvr. mvr_timerange returns a new
  MVR (inplace=True for the old behaviour). MVR_MatVecRepn arrays are
  read-only copies.

Representations (new)

- conin.representations: Representation, register_representation,
  build_representation, supported_representations; kinds "pyomo",
  "pyomo_strictly_feasible", "pyomo_network_flow", "toulbar2",
  "variable_elimination", "matvec", "oracle", "recursive", "mvr". Every
  representation() call builds a new object; structure parameters (start,
  stop, ...) are build arguments and per-query inputs go to create_model().
  The create_model(evidence=...) of the "pyomo", "pyomo_strictly_feasible"
  and "toulbar2" representations of an HMM takes the evidence of the
  unrolled DBN ({("E", t): label}) or the observations as a list, as
  map_query does.
- representation("oracle") is an OracleHMMRepresentation (model, hmm,
  constraints), representation("mvr") an MVRHMMRepresentation (model, mvrs:
  deep copies of prebuilt MVRs, aligned to the HMM) and
  representation("pyomo_network_flow") a PyomoNetworkFlowHMMRepresentation
  whose create_model(observed=) returns (model, data); their .chmm, .hmm,
  .data and generate_* attributes are gone.
- The factor representation (S, J, v, w) is now (S, X, assignment, w):
  variables are indexed by i in Q with values v in S[i], factors by f in F
  and their configurations by x in X[f], and assignment[f, x, i] is the
  value of variable i in row x of factor f. The IP variables are
  model.q[i, v] and model.r[f, x].
  The "pyomo" and "pyomo_strictly_feasible" representations take X= and
  assignment= and have .X and .assignment attributes (were J and v), JDict
  is XDict, VDict is AssignmentDict, and model._c5_data.IRS is
  model._c5_data.FIV (no aliases).
- On network-flow models, M.V is a PyomoVarWrapper: a missing variable raises
  KeyError and a wrong number of arguments ValueError (they returned None and
  a KeyError).
- The DBN and HMM representations of the pyomo, toulbar2 and
  variable_elimination backends share their time range (start, stop, time_steps, the constraint data) through
  the mixins of conin.representations.unrolled; the DBN builders default stop
  to 1 and the HMM builders require it. The backend appliers share their
  dispatch (conin.representations.base.apply_constraints): constraints of
  several families, or of a family the backend does not apply, raise TypeError
  with the same message for every backend.
- The variable_elimination representations have indicator_factors, the
  indicator factors of the constraints (the last factors of ve_model).
- Smoek constraints without the smoek package raise ImportError for every
  backend (the pyomo and toulbar2 translators raised TypeError).
- Unconstrained models have representation(kind, **structure_params) too:
  model.representation(kind) is the representation of the model without
  constraints, e.g. hmm.representation("matvec") instead of
  ConstrainedGraphicalModel(hmm).representation("matvec").

Inference

- map_query normalises every model and dispatches on the representation; the
  private dispatcher modules (OptimizationInference, CFNInference,
  AStarInference, ViterbiInference, VariableElimination) and the empty
  conin.inference.{mn,bn,dbn,hmm} packages are removed. CHMM inputs are no
  longer accepted.
- New method="mvr_viterbi" (torch): the solution also has augmented; dict
  evidence is sparse.
- New integer_program formulation, ip_formulation="strictly_feasible" (for
  MN, BN, DBN and HMM), on the new "pyomo_strictly_feasible"
  representation: the integer program keeps the factor configurations of
  probability zero, at a large penalty, so it is feasible whenever the
  constraints and evidence are. A query whose only assignments have
  probability zero ends with "zero_probability", and one whose constraints
  exclude every assignment with "infeasible" (the default formulation
  reports "infeasible_or_zero_probability" for both).
- integer_program on a model with a factor whose values are all zero (every
  assignment has probability zero) returns no solution, with
  "infeasible_or_zero_probability" as toulbar2 and variable_elimination do,
  or "zero_probability" with ip_formulation="strictly_feasible" (it made
  the factor uniform and returned an assignment).
- mvr_viterbi on the CPU, when every MVR is homogeneous and enforced over
  the whole horizon (no time_range, or [0, T - 1]), searches only the
  augmented states that are reachable and from which every MVR can still
  accept, in NumPy and float64, instead of the full product of the mediation
  spaces in torch. Many MVRs no longer multiply the state space (sixteen
  small MVRs over six hidden states went from about 4e9 augmented states to
  9), and a step is a few NumPy calls instead of a few dozen torch calls (an
  HMM with 6 hidden states and 3000 steps: about 15x faster). An infeasible
  query can now name an earlier time at which the lattice died.
- method="a_star" with RecursiveConstraints runs recursive_a_star.
- a_star, rejection_sample_hidden and partial_is_feasible accept smoek
  constraints on the hidden states of an HMM, alone or with oracle
  constraints (the "oracle" representation compiles them into one predicate
  per sequence length, as variable elimination does). They have no partial
  check, so A* rejects a sequence that violates them only when it is
  complete. smoek constraints on the observations ("E", t) raise
  NotImplementedError there.
- A* prunes with the oracle constraints' partial_func (it never did), so it
  needs fewer iterations; with no solution it returns solution=None and
  termination_condition="infeasible" (it raised IndexError).
  Oracle predicates that take (states, data) work with A* and rejection
  sampling (they raised TypeError).
- HMM observations are read one way everywhere: a non-empty list or tuple, or
  a dict keyed by exactly 0..T-1 (InvalidInputError otherwise; evidence=None
  is refused for every method).
- start and stop mean the same for every DBN and HMM method. start must be 0
  (InvalidInputError, with the same message for every method; viterbi,
  a_star and the network-flow integer program ignored it). For an HMM, every
  method infers over 0..stop and ignores the observations after stop, which
  defaults to the last observation; a stop past it raises InvalidInputError
  (viterbi, a_star and network flow ignored stop, variable_elimination
  ignored it too, and mvr_viterbi raised unless stop covered every
  observation, and with list evidence accepted a later stop). Only
  mvr_viterbi with sparse dict observations infers past the last
  observation. log_probability_query accepts stop == start (one time step),
  as map_query does (it raised InvalidInputError).
- method="viterbi" accepts a constrained HMM without constraints; viterbi
  and a_star no longer accept an HMM_MatVecRepn. viterbi/a_star on an MN,
  BN or DBN raise InvalidInputError (was TypeError).
- integer_program: ip_formulation is understood for every model type;
  network flow refuses
  unsupported evidence with InvalidInputError (it returned None) and uses
  lp_inference for a constrained HMM without constraints.
- toulbar2: works for every model type with solver_output=; without pytoulbar2 it
  raises ImportError for every model type, as the other backends do (it
  returned a result with termination_condition "pytoulbar2 not available"); a
  partial variables query raises RuntimeError (it was ignored);
  write_uai_file writes exactly that file.
- Every MAP result has a status and a termination condition
  (conin.algorithms.inference.results): status (SolverStatus: "ok",
  "warning", "aborted" or "error") says whether the answer can be trusted
  and follows from termination_condition (TerminationCondition: "optimal",
  "infeasible", "zero_probability", "infeasible_or_zero_probability",
  "insufficient_solutions", "max_iterations", "max_time", "max_prefixes",
  "solver_error" or "unknown"; STATUS_OF), and termination_message gives
  the details, e.g. "Asked for 5 solutions, but only 2 exist: ...". A
  successful query has termination_condition "optimal" (it was "ok"), and
  A* asked for more solutions than exist reports "insufficient_solutions"
  with status "warning".
- Results are frozen dataclasses on one base,
  conin.algorithms.results.AlgorithmResults (termination_condition, status,
  termination_message, solve_time), which now also holds
  SolverStatus, TerminationCondition, STATUS_OF and DEFAULT_MESSAGES. MAP
  queries return MapQueryResults (solutions is a tuple of MapSolution;
  num_requested) instead of a Munch, and check when
  they are made that their solutions agree with the termination condition.
  status is derived from the condition and cannot be set. Each method
  makes its results once, when it is done (internally a RawMapResults that
  conin.algorithms.inference.results.finish turns into the MapQueryResults,
  scoring the solutions and dropping those of probability zero in one
  place); results have no replace method (dataclasses.replace makes a
  checked copy). Use results.to_dict() where
  results.toDict() was used; results take no attributes of your own (keep
  them next to the results, e.g. {**results.to_dict(), "total_time": t}). What only one
  method reports lives in a subclass next to that method: the integer
  program on an MN, BN or DBN returns IntegerProgramResults (cut_stats, a
  CutStats, from conin.algorithms.inference.pyomo), the network-flow
  integer program's solutions are NetworkFlowSolution (variables) and the
  MVR Viterbi's MvrViterbiSolution (augmented). map_solution is
  replaced by MapSolution(states=...), and map_results and
  no_solution_results by MapQueryResults.of(...).
- The learners (now learn methods) return LearningResults
  (conin.algorithms.learning.results: model, history, iterations and a
  termination condition "converged", "fixed_iterations" for tolerance <= 0,
  "max_iterations" or "stalled") instead of (hmm, history), or for mcem the
  last average log-probability (the fitted HMM was discarded). The
  "stopped at max_iter without reaching tol" UserWarning and the
  generalized EM's "backtracking failed" RuntimeWarning are gone: the
  termination condition and message say so.
- A query without a solution (the evidence or the constraints exclude every
  assignment, or leave only assignments of probability zero) has the same
  result for every method: solution=None, solutions=(), status "ok" and a
  termination condition in NO_SOLUTION (has_no_solution): "infeasible",
  "zero_probability", or "infeasible_or_zero_probability" for the methods
  that cannot tell the two apart (integer_program, toulbar2,
  variable_elimination, constrained a_star, mvr_viterbi). A* already
  returned no solution. Before, viterbi and
  variable_elimination returned an arbitrary assignment with log_potential
  -inf (or a finite one, for constraints) and termination_condition "ok";
  toulbar2 raised TypeError ("cannot unpack non-iterable NoneType object"),
  or RuntimeError if it found the contradiction while a constraint was
  added; integer_program raised
  RuntimeError (with solver="highs"/"appsi_highs" a Pyomo error while
  loading the missing solution); the network-flow integer program
  (also lp_inference/ip_inference) and mvr_viterbi raised
  InvalidInputError. Only a proof of infeasibility gives this result: other
  solver failures (e.g. a time limit) still raise RuntimeError, and
  integer_program with solver="or_topas" still raises for an infeasible
  model. The network-flow representation's create_model still raises, now
  InfeasibleQueryError (conin.exceptions), a subclass of InvalidInputError.
- map_query(method="mvr_viterbi") and mvr_marginal_map return
  MapQueryResults instead of a path or a (path, augmented, score) tuple;
  return_score is gone (the solution's log_potential is the score). The MVR
  Viterbi's solution is an MvrViterbiSolution (states is the hidden path,
  augmented the augmented path); marginal MAP's is an
  MvrMarginalMapSolution whose states maps each query time to its hidden
  state and whose log_potential is the log of the maximized marginal. With
  no feasible path both return no solution, with termination_condition
  "infeasible_or_zero_probability" and a termination_message naming the
  time at which the lattice died (mvr_viterbi raised InfeasibleQueryError,
  mvr_marginal_map InvalidInputError).
- The other MVR queries raise InfeasibleQueryError (an InvalidInputError, as
  before) when no path satisfies the constraints, so it can be caught apart
  from invalid arguments: mvr_satisfaction_probability, mvr_satisfaction_time,
  mvr_sample, mvr_stopped_sample (also when min_length leaves no stopping
  time), mvr_forward_backward, mvr_baum_welch and mvr_generalized_em; the
  learners' "Sequence i: ..." message keeps the type (it was always
  InvalidInputError).
- The states of a solution are in the order of the model's nodes (the
  unrolled ones for a DBN) for every MN, BN and DBN method; integer_program
  and variable_elimination returned them in the order of the CPDs, so the
  same query printed differently depending on the method.
- DBN queries with stop=None unroll over 0..t for every method, where t is
  the latest time in the evidence and the variables of the query, and at
  least 1, as log_probability_query does with its assignment and evidence
  (map_query unrolled over 0..1, and evidence at a later time raised
  KeyError, or InvalidInputError "Unknown evidence variable" for
  variable_elimination).
- variable_elimination: on a constrained Markov network it keeps the user
  evidence and no longer forces a scope node to 1; an unsupported constraint family raises
  InvalidInputError (was TypeError).
- The query-check messages changed: a partial variables query raises
  RuntimeError("Partial MAP queries are only supported by
  method='variable_elimination'; ...").
- The pgmpy options prune_network and create_MN are removed: like any other
  unknown option, they raise TypeError for every method (False was accepted
  and True raised RuntimeError).
- integer_program, toulbar2 and variable_elimination have one solver per
  backend for MN, BN and DBN, and solve an HMM as its unrolled DBN, so the
  options mean the same for every model type: progress=True (timing=True
  before) is honoured by the integer program on DBNs and HMMs (it was ignored).
- Method options are validated by one pydantic class per (task, method),
  in the new conin.options (pydantic is a new dependency); the docs list
  each method's options and when each applies. Every method raises
  TypeError for an option it does not take, so a misspelt option is not
  silently ignored: variable_elimination and viterbi ignored unknown options
  (e.g. solver=). The message is the same for every method ("Unexpected
  options for map_query(method=...): ... (it takes: ...)"); for
  integer_program, toulbar2, a_star and mvr_viterbi it was Python's message,
  which named an internal function. An option of the wrong type raises
  InvalidInputError, with no conversion (num_solutions="3" and solver_output="no" or
  solver_output=1 are errors; numpy integers and bools are taken), and an option that does not apply to the query raises
  InvalidInputError before it runs: e.g. use_cut_generation with
  ip_formulation="network_flow" (it was ignored with a warning), progress
  with another formulation, the c5_* cut options without solver="gurobi" and
  use_cut_generation=True, write_lp_file with solver="or_topas", and
  topas_method without solver="or_topas" (they were ignored).
- integer_program takes num_solutions and topas_method as options, as
  a_star takes num_solutions; they were or_topas entries of solver_options.
  num_solutions (1 by default, at least 1) is the number of solutions for
  every formulation; above 1 it needs solver="or_topas" (InvalidInputError
  otherwise), and solver="or_topas" without it finds one solution (it found
  up to or_topas's default of 10). topas_method is "balas" (the default) or
  "gurobi_solution_pool". solver_options are passed to the solver as they
  are, and raise InvalidInputError if they set an option CONIN sets itself:
  num_solutions, tee (solver_output) or topas_method for or_topas, and with cut generation
  on Gurobi LazyConstraints (and PreCrush with c5_user_cuts) to another
  value than 1, compared without case as Gurobi does (CONIN overwrote them,
  or or_topas got the option twice).
  map_query and log_probability_query also take the options as one object,
  options=conin.options.<Method>Options(...). CONIN raises
  conin.options.OptionsBugError if its code reads an option that does not
  apply, or never reads one that does.
- What a MAP query prints is set by two options, with the same name for
  every method that has them (both False by default). solver_output=True
  shows the outside solver's output (integer_program with every
  formulation, including or_topas, and toulbar2). progress=True prints
  CONIN's own steps: their times (integer_program, toulbar2,
  variable_elimination), the model sizes (network flow) and the search
  state (a_star); viterbi and mvr_viterbi print nothing and do not take it.
  solver_output replaces tee (the factor formulations), quiet (network
  flow, where quiet=True was the default) and toulbar2's numeric verbose
  (solver_output=True is toulbar2's verbosity 0, the default -1). progress
  replaces debug (a_star and network flow) and the timing= keyword of
  map_query. The old names raise TypeError like any unknown option.
  The progress lines are the same for every method: each starts with the
  seconds since the query started and says, in words, which model is built
  (with its numbers of variables and constraints), which solver runs, and
  how it ended; they replace each backend's own debug lines (internal
  function names, network-flow index-set sizes, "ninfeas").
  progress=True (debug=True) on network flow without constraints no
  longer raises AttributeError (it printed an index set the model does not
  have).
- load_model and save_model take progress=True (False by default), which
  prints the same timed lines as map_query ("Loading <file>", "Loaded a
  DiscreteBayesianNetwork"). It replaces their quiet argument: quiet did
  nothing in save_model and save_uai, and in load_model quiet=False printed
  one untimed line. load_uai's verbose (a dump of the parsed sections) and
  create_dbn_from_hmm's debug (a print of the CPDs) are removed. The old
  names raise TypeError. The convert_pgm command keeps --quiet.
- New learn(model, observations, method=...), the one entry point of the EM
  learners, as map_query is for MAP queries: method="mvr_baum_welch",
  "mvr_generalized_em" or "mcem" (required, no default: they maximise
  different objectives). mvr_baum_welch, mvr_generalized_em and mcem are no
  longer public. Their options are validated by one class per method in
  conin.options (MVRBaumWelchLearnOptions, MVRGeneralizedEMLearnOptions,
  MCEMLearnOptions), with the same names for every learner:
  max_iterations, tolerance and progress (max_iter, tol,
  convergence_tolerance, inner_max_iter, inner_tol and verbose are gone and
  raise TypeError). progress=True prints each iteration's objective with
  the seconds since the start, as map_query does. Options of the wrong type
  or out of range raise InvalidInputError, including NaN and infinite
  tolerances, which mvr_baum_welch and mcem took.
- learn returns the learned HMM with the constraints of the model it was
  given: results.model is a ConstrainedGraphicalModel for a constrained
  input (the learners returned the bare HMM, dropping the constraints), and
  goes straight into map_query. mcem takes its states from the model
  (hidden_states and observable_states are gone) and its observations as a
  list of one sequence, like the other learners. A constraint family the
  method does not support raises InvalidInputError before learning starts.
- supervised_learning and learn are exported by conin.
- The keyword options of mvr_sample, mvr_stopped_sample,
  mvr_satisfaction_probability, mvr_satisfaction_time and
  supervised_learning are validated as the method options are (the new
  conin.options.validated checks them against the function's annotations):
  an unknown keyword raises TypeError with the same message ("Unexpected
  options for mvr_sample: ... (it takes: ...)"), and a value of the wrong
  type or out of range raises InvalidInputError ("Invalid options for
  mvr_sample: dtype='float64': ..."). dtype, device, generator and the
  return_* flags were not checked (a wrong one failed inside torch, or a
  truthy return_* value was taken as True); num_samples and min_length
  raised InvalidInputError("... must be a positive integer"), now the
  pydantic message.
- supervised_learning takes the labelled sequences as hidden= and observed=
  lists, besides simulations= records (exactly one of the two). Its
  tolerances default to 1e-4 in the signature (None meant 1e-4) and must be
  finite and at least 0 (InvalidInputError; None is no longer taken).
- A value that fits no member of an option's union type (e.g. str |
  torch.device) gives one part per option in the "Invalid options" message,
  instead of one per union member under pydantic's internal names.
- New entry point conin.sample(model, method=..., num_samples=...,
  evidence=..., stop=..., rng=...) returns SampleResults
  (conin.algorithms.sampling.results), like map_query and learn: samples
  (each a Sample with states in the format of map_query's solution states,
  and for an HMM sampled without observations the sampled observed),
  termination_condition, status, termination_message and solve_time. The
  methods: forward (BN, DBN and HMM without constraints; a DBN's samples are
  keyed (node, t) over 0..stop, stop=1 by default), ffbs (the posterior of
  an HMM given its observations), rejection (HMMs with oracle or smoek
  constraints, with or without observations) and mvr_ffbs (MVR constraints,
  torch). Their options (conin.options.ForwardSampleOptions,
  FFBSSampleOptions, RejectionSampleOptions, MVRFFBSSampleOptions) are
  validated as the other method options are. New termination condition
  "completed" (status "ok"): the samples asked for were drawn.
- sample's method is optional: by default the model and its constraints
  choose (conin.algorithms.sampling.default_method): forward, ffbs for an
  HMM with observations, and for a constrained HMM mvr_ffbs (MVR
  constraints, observations, torch installed) or else rejection.
  results.method names the method that ran; pass it as method= to keep the
  same draws for a seed if a later version changes the default.
- Removed, replaced by sample: generate_hidden, generate_observed,
  generate_observed_from_hidden (method="forward"), rejection_sample_hidden
  (method="rejection"), mvr_sample (method="mvr_ffbs"; it takes rng instead
  of a torch generator, and its return_indices flag is gone),
  DBNSampler (method="forward"; it failed with KeyError on DBNs whose CPD
  values are dicts keyed by parent state, e.g. conin.examples'
  weather_dbn) and generate_hidden_until_state (no replacement).
  rejection_sample_hidden raised RuntimeError when it gave up; rejection
  sampling now returns the samples accepted so far with termination
  condition "max_iterations" (status "aborted"), as A* does at its limits.
  Observations of probability zero (ffbs, rejection) and MVR constraints no
  path satisfies (mvr_ffbs) give termination condition "infeasible" with no
  samples, instead of raising.
- The option solution_with_fixed is removed; use solution_with_evidence,
  which integer_program, toulbar2 and variable_elimination take (it adds the
  evidence to solution.states). On an HMM, whose solutions hold only the
  hidden states, solution_with_evidence raises InvalidInputError (it was accepted,
  and the integer program raised AttributeError with list evidence).
  toulbar2 took the two as synonyms and variable_elimination ignored
  solution_with_fixed; the integer program returned the nodes with a fixed
  indicator variable instead of the evidence. The integer program also left
  out of every solution a node whose indicator a pyomo constraint fixed (the
  solution had no log_potential); it now keeps it, as it is not evidence.
- lp_inference and ip_inference (the network-flow integer program) pass
  solver_options to the solver (they were ignored for every solver but
  or_topas), and with solver="or_topas" pass solver_output to both
  topas methods. The integer program on the other models passes it to the
  "balas" topas method too.
- The per-backend inference_pyomo_map_query_*, inference_toulbar2_map_query_*
  and inference_variable_elimination_map_query_* functions (MN, BN, DDBN,
  HMM) are removed; call map_query(pgm, method=...) instead (see the
  migration table).
- map_query is the only public MAP function: the per-algorithm functions
  (viterbi, a_star, recursive_a_star, lp_inference, ip_inference,
  mvr_viterbi) and the model-solving functions solve_pyomo_map_query_model,
  solve_toulbar2_map_query_model and
  solve_variable_elimination_map_query_model are removed. Each was the
  algorithm behind a map_query method, with its own argument checks;
  map_query(pgm, method=...) runs the same algorithm with the same results
  and the same checks for every method (see the migration table). To work
  with a backend's model, build it with
  cmodel.representation(kind).create_model(...) and solve it yourself.
  mvr_marginal_map, a different query, stays public until it has a query
  function of its own.
- Every MAP result has the same keys for every method
  (conin.algorithms.inference.results): solution, solutions, status,
  termination_condition, termination_message and solve_time (viterbi, a_star, recursive_a_star and
  mvr_viterbi had no solve_time; variable_elimination had no solutions or
  termination_condition; the HMM methods returned observed;
  recursive_a_star had no solution). Every solution has states,
  log_potential and solver_objective. HMM solutions no longer have hidden (it
  was the same as states). log_potential is
  conin.algorithms.scoring.log_potential of the assignment with the evidence
  on the model without its constraints (for an HMM, log P(hidden,
  observed)), so it is the same for every method; it replaces log_likelihood
  (viterbi, A*, network flow, mvr_viterbi) and log_factor_sum (integer
  program; it was the IP objective, whose factors are
  normalised per factor, so it was not log P(x): -10.21 instead of -3.97 for
  the same HMM path). The backend's objective is solver_objective (the IP
  objective, or toulbar2's primal bound, an integer cost). A partial MAP query
  (variable_elimination with variables=) gets log_potential None, as do the
  solve_*_map_query_model functions, which do not see the model.
- The or_topas solutions of an HMM integer program (ip_formulation=
  "markov_network") are all converted to hidden states (only the first was;
  the others kept the unrolled ("H", t)/("E", t) keys).

Scoring

- log_probability and log_potential move to conin.algorithms.scoring.
  log_potential accepts DBNs, HMMs and constrained models (-inf when
  infeasible); log_potential and log_probability raise TypeError for pgmpy
  models (convert them with conin.util.pgmpy.convert_pgmpy_to_conin);
  evidence= is removed (it returned the joint); an assignment that is not
  total raises InvalidInputError; missing factor entries use the factor's
  default_value. New log_probability (BN, DBN, HMM).
- New log_probability_query(pgm, assignment, *, evidence=None,
  method="variable_elimination", start=0, stop=None): log P(x | e), under the
  constraints for a constrained model. It raises TypeError for pgmpy
  models, as map_query does.

Sampling and learning

- Sampling goes through conin.sample(model, method=...) (see above; the
  HMM sampling functions, rejection_sample_hidden, DBNSampler and
  mvr_sample of earlier 2.0 development versions are removed).
- Every NumPy sampler takes rng (None, a seed or a numpy.random.Generator;
  conin.util.as_rng): the HMM sampling functions, rejection_sample_hidden,
  mcem and DBNSampler(dbn, rng=...). They no longer use NumPy's global random
  state, so numpy.random.seed has no effect on them and the draws for a given
  seed changed. HiddenMarkovModel.set_seed is removed (it only called
  numpy.random.seed), the conin.examples HMM builders no longer reset the
  global seed, and random_hmm(seed=...) is random_hmm(rng=...).
  Util.sample_from_vec takes the generator as a second argument.
- generate_hidden_until_state takes max_steps (default 10000) and raises
  RuntimeError if the target is not reached within that many states (it
  looped forever when the target became unreachable, e.g. after an absorbing
  state).
- DBNSampler.sample(T, N) is sample(time_steps, num_samples) and returns a
  list of traces (was a dict keyed 0..N-1); DBNSampler(G) is DBNSampler(dbn).
- mcem(app=...) takes a constrained (or bare) HMM, samples from the
  re-estimated HMM each iteration and trains on the samples it scores (its
  results change), and no longer writes the HMM back to app.
- The torch MVR algorithms take a constrained HMM with MVR constraints (or a
  bare HMM); other constraint families raise InvalidInputError. They are
  named mvr_*, without the backend and the model type: mvr_viterbi,
  mvr_marginal_map, mvr_satisfaction_probability, mvr_satisfaction_time,
  mvr_sample (FFBS), mvr_stopped_sample, mvr_forward_backward,
  mvr_baum_welch and mvr_generalized_em; mvr_constraints(formula) builds the
  MVR constraints of a formula for ConstrainedGraphicalModel. Their
  packages do not import torch until a function is used.
- mvr_satisfaction_probability and mvr_satisfaction_time may omit target=
  when the model has a single constraint.

I/O and conversion

- File I/O moves from conin.common to conin.io; load_model/save_model accept
  only model_type="conin" (the default): model_type="pgmpy" (loading and
  saving pgmpy models) is removed. The convert_pgm script is
  conin.io.convert_pgm:main (same name and options).
- pgmpy conversion moves from conin.common.pgmpy to conin.util.pgmpy
  (convert_pgmpy_to_conin, and the new convert_conin_to_pgmpy_bn and
  convert_conin_to_pgmpy_mn). MapCPD and is_polytree for pgmpy models are
  removed; the new conin.graphical_models.is_polytree checks CONIN Bayesian
  networks.
- BIF files are read and written natively by the new conin.io.bif
  (load_bif, save_bif), also gzipped (.bif.gz), for the bnlearn/JavaBayes
  dialect: comments, property statements, quoted and multi-word names, the
  old "probability ( node parents )" header, table entries (also for nodes
  with parents) and default entries. Loaded nodes and states are strings, in
  the file's order; save_bif writes labels with str (quoted when needed) and
  probabilities exactly. They no longer need pgmpy. Saving any other model
  than a Bayesian network as BIF raises TypeError (a Markov network was
  converted to pgmpy first).
- pgmax, pomegranate and pyagrum support (converters, loaders, model_type
  values and the pgmax/pomegranate/pyagrum/pgm-all extras) is removed;
  load_model with those model_type values raises InvalidInputError
  ("Unexpected model type").
- conin.common.pgmpy.log_potential and conin.common.pgmpy.custom_VE (dead,
  untested code) are removed.
- conin/mediation_variables (an unused NumPy prototype of the mediation
  variable algorithms, with its notebooks) is removed; the MVR algorithms are
  in conin.algorithms.inference.mvr, conin.algorithms.other_queries.mvr,
  conin.algorithms.learning.mvr and conin.algorithms.sampling.mvr.
- The format loaders and saver are renamed to match: load_uai, save_uai and
  load_cfn (were load_conin_model_from_uai, save_model_uai and
  load_conin_model_from_cfn); load_model/save_model are unchanged.
- New extras: toulbar2 (pytoulbar2) and torch.
- conin.util.pgmpy imports pgmpy when a converter is called, not when conin
  is imported.
- Hidden Markov models are saved and loaded with save_model/load_model as
  CONIN JSON (.json or .json.gz): a tagged document ("format":
  "conin.HiddenMarkovModel", "version": 1) with the state order and the
  nonzero probabilities, so a loaded model equals the saved one. State
  labels must be JSON values (strings, numbers, booleans, None).
  conin.io.save_json/load_json also work on JSON text. load_model still
  reads the files of the removed HiddenMarkovModel.write_to_file and
  read_from_file methods.
- conin.io errors follow one policy: a missing file raises
  FileNotFoundError (was RuntimeError); malformed or invalid file content
  raises the new conin.exceptions.ModelFileError, an InvalidInputError and
  a ValueError (UAI/CFN parse errors were ValueError, and int()/float()
  failures or bad variable indices escaped as bare ValueError/IndexError);
  an unknown file suffix or model_type, cost_scale <= 0 and load_cfn without
  a filename or string raise InvalidInputError (were RuntimeError or
  ValueError); a model a format or converter cannot hold raises TypeError
  (save_uai, BIF, convert_conin_to_pgmpy_bn/mn and convert_pgmpy_to_conin
  raised ValueError or RuntimeError); the converters raise ImportError
  without pgmpy. NotImplementedError for unsupported CFN features (as
  before) and non-discrete BIF variables. load_model now passes its options to the UAI and
  JSON readers too, so an option they do not take raises TypeError.
- load_cfn reads the knapsackv functions that toulbar2 1.4.0.3 and later
  write, with deltacosts, lb and assigneddeltas parameters, when those are
  zero (a hard constraint); nonzero values raise NotImplementedError. Before,
  any of these parameters raised NotImplementedError.

Errors

- conin.exceptions documents which error CONIN raises when, and every
  module follows it:
  - InvalidInputError is a ValueError (it was a plain Exception), and
    replaces the remaining bare ValueErrors: an unknown method or
    ip_formulation in map_query/log_probability_query, a constraint
    function with more than two arguments, registering a second
    representation builder for a key, invalid DBNSampler arguments, an
    unknown or_topas topas_method (was RuntimeError), and
    supervised_learning without simulations and with start_tolerance=0
    (was "YOU SHOULD NOT SEE THIS"). Code that caught ValueError still
    catches all of these.
  - A constrained model built with a model of another class, and
    rejection_sample_hidden with something that is not an HMM, raise
    TypeError (was InvalidInputError), as map_query does.
  - model.V() with other than 2 or 3 arguments in Pyomo, toulbar2 and
    smoek constraint functions raises TypeError (was ValueError).
  - NotImplementedError (a RuntimeError, so code that caught RuntimeError
    still catches it) for a partial MAP query with a method other than
    variable_elimination and for omitted c5 constraints with a solver
    other than gurobi (both were RuntimeError), and for nonlinear or
    quadratic Pyomo constraints with toulbar2 (was ValueError).
  - solver="or_topas" without or_topas raises ImportError (was
    RuntimeError).
  - DynamicDiscreteBayesianNetwork.states_of/card of an unknown node raise
    KeyError (was ValueError), as for the other models.
  - ModelFileError is unchanged (an InvalidInputError, so a ValueError).
  - InsufficientSolutionsError is removed: a MAP query reports too few
    solutions in its result (termination_condition "insufficient_solutions"
    or one of NO_SOLUTION).

Configuration

- conin.config.default_mip_solver is looked up the first time it is used,
  not when conin is imported. The Pyomo inference functions default to
  solver=None, which means the default solver; the new
  conin.config.mip_solver(solver) resolves it and raises RuntimeError if no
  MIP solver is available (gurobi, glpk, highs or appsi_highs).
- conin.config.conin_home (the unused conin_HOME environment variable) is
  removed.

Bug fixes

- The validation of DiscreteBayesianNetwork now rejects a node without a CPD
  or with more than one, a distribution that does not sum to 1, a missing
  parent state and a cycle (it accepted all of them; inference then failed
  later or gave wrong results). DynamicDiscreteBayesianNetwork.check_model()
  was a placeholder that returned True: the validation now unrolls the DBN
  until every CPD template applies (plus one time step) and checks the
  unrolled network, so e.g. an initial CPD for a time where a template also
  applies raises InvalidInputError ("Invalid dynamic Bayesian network
  ..."). create_bn_from_dbn moved to
  conin.graphical_models.dynamic_bayesian_network (still exported by
  conin.graphical_models).
- List-valued CPDs and factors with the wrong number of values were
  truncated (or left states without a probability) without an error; they
  now raise InvalidInputError. A DiscreteMarkovNetwork whose nodes were
  only named by its factors had no states, so inference raised KeyError.
  A DynamicDiscreteBayesianNetwork accepted CPDs for nodes that are neither
  static nodes nor (dynamic node, time) pairs, and unrolling made up nodes
  such as ("W", <TimeIndex>); they are now rejected, and so are CPD times
  that are neither integers nor written with the network's t (e.g.
  ("A", None) raised AttributeError). The list-valued
  CPDs of a DiscreteBayesianNetwork no longer need the CPDs of their
  parents to come first when the parents' states are inferred.
- map_query(method="variable_elimination") added the evidence to
  solution.states when the model had constraints, but not without them.
  It now adds it only with solution_with_evidence=True, as integer_program
  and toulbar2 do.

- map_query(method="toulbar2") returned an assignment of probability zero
  (log_potential -inf) when the evidence and the constraints left no
  assignment of positive probability: toulbar2 encodes a zero probability
  as a large finite cost. The scoring now drops solutions of probability
  zero, so every method returns no solution then. Found by the new
  randomized cross-method tests (conin/algorithms/tests), which compare
  every MAP method, A* top-k, partial MAP and log_probability_query with
  brute force on small random models (CONIN_RANDOM_CASES sets the number
  of cases).

- save_uai (then save_model_uai) replaces the file extension with os.path.splitext: a dot in
  a directory name, or a "./" prefix, wrote another file.
- Saving a CONIN model to a .bif file no longer raises "Unknown format" after
  writing it.
- toulbar2 queries work after reading a .cfn file with pytoulbar2 (its global
  input-format options are reset).
- solver="or_topas" no longer mutates the caller's solver_options.
- convert_pgmpy_to_conin keeps one CPD per template when pgmpy holds a CPD
  for several time slices (the unrolled network had two CPDs per node).
- map_query on a one-observation HMM (integer_program, toulbar2,
  variable_elimination) no longer raises AssertionError; create_bn_from_dbn
  with start > 0 raises InvalidInputError instead of AttributeError.
- variable_elimination works with a factor-oracle or smoek constraint
  over one node (e.g. model.V("A", 0) == 1, or a constraint on one hidden
  state of an HMM); it raised KeyError.
- Smoek constraints can declare their own variables (e.g.
  model.y = smoek.binary_variable()). integer_program supports every kind,
  and toulbar2 binary and bounded integer ones (each becomes a toulbar2
  variable without cost); toulbar2 raises NotImplementedError naming a
  continuous or unbounded variable, and variable_elimination,
  log_probability_query, a_star and is_feasible naming any such variable. Before,
  every method but integer_program raised KeyError.
- integer_program puts the components of smoek constraints on a block,
  smoek_constraints, of the Pyomo model. Before, a smoek component named like
  one of the model's own (x, y, c1, c2 or the objective o) replaced it, so
  e.g. a smoek constraint named o removed the objective and the MAP was wrong.
  The toulbar2 translation does the same on its temporary Pyomo model, where
  a smoek component named V_to_tb2 or V_conin_temp broke the query.
- A pyomo constraint that assigns a component to a name the integer program
  already uses, CONIN's own (x, y, c1, c2, c5, o; hmm for the network flow)
  or one set by an earlier constraint, raises InvalidInputError naming the
  constraint and the components, and so does one that sets
  smoek_constraints when the model also has smoek constraints. Before, Pyomo
  replaced the earlier component with only a warning, so e.g. two
  constraints that both set model.cnt kept only the second one and the MAP
  was wrong.
- DiscreteMarkovNetwork.with_factor keeps the new factor's edges: once the
  inferred edges had been read, they were passed on as if they had been given,
  so the new model's edges missed those of the added factor.
- The network-flow integer program with solver="or_topas" returns solutions
  with states (they had variable_value instead, so dict evidence failed).
- recursive_a_star with num_solutions > 1 returns the num_solutions most
  likely feasible sequences. It merged the prefixes with equal (last state,
  length, constraint state) into one search node that kept only the best
  prefix, so it could skip sequences. A merged node now keeps its
  num_solutions best prefixes. A* and recursive A* share one search
  (conin.algorithms.inference.hmm_a_star); recursive A* also runs on the
  matvec arrays instead of dicts. When the search finds no solution, both report
  no solution for every
  num_solutions (it was "ok" for num_solutions > 1, except when recursive
  A*'s first step was already infeasible).
- A* and recursive A* report "max_iterations" or "max_time" in
  termination_condition (status "aborted", the limit and the number of
  solutions found in termination_message) when a limit stops the search
  (it was overwritten with "infeasible"). The new limit max_prefixes (also
  an option of map_query(method="a_star")) bounds the number of prefixes in
  the open set, and so the memory of the search, which max_time does not:
  it reports "max_prefixes".
- generate_hidden, generate_observed and rejection_sample_hidden with
  time_steps=0 return an empty list (they returned one state).
- Invalid user input raises an exception instead of failing an assert (the
  checks were skipped under python -O):
  - the validation of DiscreteMarkovNetwork and DiscreteBayesianNetwork
    raises InvalidInputError (was AssertionError, or RuntimeError for an edge
    to an unknown node);
  - the "pyomo", "toulbar2" and "variable_elimination" HMM representations
    without stop,
    observations that no hidden state can emit in the network-flow model,
    lp_inference with num_solutions != 1, and supervised_learning/mcem without
    hidden or observable states raise InvalidInputError;
  - a mixed list of pyomo or toulbar2 constraints raises TypeError;
  - a UAI file with an inconsistent function table raises ModelFileError, a
    missing UAI file FileNotFoundError (as for CFN files), and MapCPD
    argument errors ValueError.
- The progress=True (timing=True) output of variable elimination prints its STOP line with
  the elapsed time.
- mcem stops when the average log-probability converges (it never updated
  the previous value, so it always ran max_iterations iterations), and no
  longer asserts that the Monte Carlo estimate never increases.
- The UAI reader joins every pair of nodes in a Markov-network factor (it
  joined only the last node to the others, so pgmpy rejected the converted
  model: saving such a model as .bif failed). A truncated UAI file raises
  ModelFileError (was StopIteration). Saving a DBN with dynamic nodes as UAI
  raises InvalidInputError asking to unroll it (was KeyError).
- The CFN reader rejects an object as a variable domain and a cost function
  whose costs are all infinite (it gave NaN factor values).
- mvr_precedence rejects MVRs that are neither HomMVR nor InhomMVR
  (InvalidInputError; was TypeError), and an MVR constraint function without
  arguments raises ValueError when it is defined (it failed when called).
- HomMVR and InhomMVR reject empty hidden or mediation state lists
  (InvalidInputError; an empty HomMVR failed in NumPy with "argmax of an
  empty sequence"). mvr_kfold_product, mvr_kfold_product_prefix and
  mvr_operator_fn(arity=...) reject True and False as integers.
- MVR_MatVecRepn accepts plain nested lists for a homogeneous MVR, and
  raises InvalidInputError naming the array for a ragged or non-numeric one
  (it raised a NumPy ValueError, or a misleading "must be a 3D array").
- Factors whose dict values omit assignments (they get the factor's
  default_value) work with save_uai, toulbar2, the integer program and
  convert_conin_to_pgmpy_mn: save_uai, toulbar2 and the converter raised
  KeyError, and the integer program left the omitted assignments out of the
  model (as if their weight were 0), so it could return a wrong assignment or
  no solution.
- viterbi, a_star, recursive_a_star, lp_inference and ip_inference raise
  InvalidInputError for empty observations, as map_query does (the first
  three raised IndexError).
- rejection_sample_hidden no longer draws one more sample after the last
  rejected one (it was never checked, but it advanced NumPy's random
  state); the error says how many samples were rejected (max_failures + 1).
- load_uai with neither a filename nor a string raises InvalidInputError,
  as load_bif, load_cfn and load_json do (it raised AttributeError).
- convert_pgm says that a model with constraints (a CFN file with knapsack
  constraints) can't be written to UAI or BIF, instead of failing in
  save_model with an error that didn't say why.
- OracleConstraint(same_partial_as_func=True) raises InvalidInputError
  without func (A* then called None) or together with partial_func (which
  was ignored).
- or_constraints, xor_constraints and and_constraints take any iterable of
  constraints, as documented: a generator gave a constraint without its
  members, since the name used them up.
- convert_conin_to_pgmpy_mn passes the states to pgmpy: the pgmpy factors
  numbered them 0, 1, ..., so a Markov network whose states are labels
  (e.g. "e", "-e") came back from convert_pgmpy_to_conin with other
  states.
- integer_program with solver="or_topas" returns no solution
  ("infeasible_or_zero_probability") for an infeasible model, as the other
  methods do: or_topas raised a bare Exception ("No-good cut analysis
  cannot be applied"). The other failures of its first solve give status
  "error" (termination_condition "solver_error", or_topas's message in
  termination_message), and fewer solutions than num_solutions give
  "insufficient_solutions". A MIP solver that stops at a time or
  iteration limit, or fails, gives status "aborted" or "error" with
  Pyomo's termination in termination_message (it raised RuntimeError).
  With ip_formulation="network_flow", an HMM without constraints
  is solved as an integer program, which or_topas can enumerate (the LP it
  was solved as failed with "Attempting to use an unavailable solver").
- mcem samples the hidden sequences of its E-step from their posterior
  given the observations (forward filtering, backward sampling, then
  rejection of the infeasible ones). It sampled them from the HMM without
  the observations, so it learned nothing from them: every emission row
  became the frequency of the observed symbols. It now recovers the HMM
  that generated the data. Observations of probability zero under the
  starting HMM raise InvalidInputError.
- The integer program of a Markov network with two factors over the same
  nodes (in the same order) kept only the last one: the factors' rows were
  stored under the same name, so map_query(method="integer_program") could
  return an assignment that isn't the MAP, without an error.
- HiddenMarkovModel raises InvalidInputError, saying to pass hidden_states
  or observable_states, when it can't sort the labels to order the states
  (e.g. 1 and "a"); it raised sorted()'s TypeError.

Known issues

- DBNs and HMMs can only be unrolled from start=0 (start is kept so that a
  later start can be supported without another API change).
- toulbar2 constraints are hard only if every forbidden assignment costs at
  least toulbar2's upper bound: costs that are merely large are cheaper than
  the model's costs, which CONIN scales up, and the solution may violate
  them. Give forbidden assignments the cost float("inf") in AddFunction. The
  violation cost of a global cost function (AddGlobalFunction) can't be made
  hard this way.

-------------------------------------------------------------------------------
Conin 1.1.1
-------------------------------------------------------------------------------

- Fixed pypi README format.

-------------------------------------------------------------------------------
Conin 1.1
-------------------------------------------------------------------------------

- Fix issue where evidence was being ignored for MPE optimization
- Added the "V()" functor to simplify the expression of constraints
- Added converter from conin BN to pgmpy BN
- Added converter from HMM to DBN
- Documentation updates, including conin logo
- Added GitHub actions for testing
- Added ability to enumerate alternative MPE solutions using optimization 
- Integrated Toulbar2 solver for MPE inference
- Added constraint function decorators
- Added UAI writer

-------------------------------------------------------------------------------
Conin 1.0
-------------------------------------------------------------------------------

- Initial release.
