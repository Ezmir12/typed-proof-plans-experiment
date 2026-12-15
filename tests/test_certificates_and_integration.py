"""Exact boundary, rejection, and acceptance tests for kernel certificate checkers."""

from fractions import Fraction

from tpps.adapters.kernel import Certificate, recheck
from tpps.adapters.mathematics_ai_atp import convert_search_result
from tpps.adapters.persistent_atp import export_plan_to_commit_gate_and_mork
from tpps.core.evidence import Evidence, Formal
from tpps.core.plan import Layer, MethodInstance, Plan, StmtNode
from tpps.core.stmt import Const, Shape, Stmt, Var


def test_lpo_accepts_precedence_and_lexicographic_drop_and_rejects_inversions():
    good = Certificate(
        "lpo",
        {
            "precedence": {"f": 2, "g": 1},
            "pairs": [
                {
                    "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                    "rhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]},
                },
                {
                    "lhs": {
                        "kind": "App",
                        "head": "f",
                        "args": [
                            {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                            {"kind": "Var", "name": "y"},
                        ],
                    },
                    "rhs": {
                        "kind": "App",
                        "head": "f",
                        "args": [{"kind": "Var", "name": "x"}, {"kind": "Var", "name": "y"}],
                    },
                },
            ],
        },
        "v1",
    )
    assert recheck(good) is True

    bad_inversion = Certificate(
        "lpo",
        {
            "precedence": {"f": 1, "g": 2},
            "pairs": [
                {
                    "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                    "rhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]},
                },
            ],
        },
        "v1",
    )
    assert recheck(bad_inversion) is False

    bad_float_prec = Certificate(
        "lpo",
        {
            "precedence": {"f": 2.0, "g": 1},
            "pairs": [
                {
                    "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                    "rhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]},
                },
            ],
        },
        "v1",
    )
    assert recheck(bad_float_prec) is False


def test_polyinterp_rejects_negative_quadratics_nonmonotone_and_floats():
    # x^2 - 4x + 1 is negative at x = 2 even though it is positive for large x.
    non_positive_quadratic = Certificate(
        "polyinterp",
        {
            "interpretations": {
                "f": {"arity": 1, "terms": {"0^2": 1, "0": -4, "": 1}},
                "g": {"arity": 1, "terms": {"0": 1}},
            },
            "pairs": [
                {
                    "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                    "rhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]},
                },
            ],
        },
        "v1",
    )
    assert recheck(non_positive_quadratic) is False

    # 2x - x^2 is not monotone on N_{>=1}.
    non_monotone = Certificate(
        "polyinterp",
        {
            "interpretations": {
                "f": {"arity": 1, "terms": {"0": 2, "0^2": -1}},
                "g": {"arity": 1, "terms": {"0": 1}},
            },
            "pairs": [
                {
                    "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                    "rhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]},
                },
            ],
        },
        "v1",
    )
    assert recheck(non_monotone) is False

    # Monotone quadratic f(x) = x^2 + x + 1 strictly dominates g(x) = x on N_{>=1}.
    valid_poly = Certificate(
        "polyinterp",
        {
            "interpretations": {
                "f": {"arity": 1, "terms": {"0^2": 1, "0": 1, "": 1}},
                "g": {"arity": 1, "terms": {"0": 1}},
            },
            "pairs": [
                {
                    "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                    "rhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]},
                },
            ],
        },
        "v1",
    )
    assert recheck(valid_poly) is True


def test_domain_calculus_exact_fraction_and_r_order_check():
    # R < r must fail even when (a-b)^2 <= (R-r)^2 holds after squaring.
    inverted_radii = Certificate(
        "domain-calculus",
        {"a": [0, 0], "r": 5, "b": [0, 0], "R": 2},
        "v1",
    )
    assert recheck(inverted_radii) is False

    # Floats must be rejected.
    float_input = Certificate(
        "domain-calculus",
        {"a": [0.0, 0], "r": 1, "b": [0, 0], "R": 2},
        "v1",
    )
    assert recheck(float_input) is False

    # Exact Fraction boundary: |3/2 - 0|^2 + 0 = 9/4 <= (5/2 - 1)^2 = 9/4.
    exact_boundary = Certificate(
        "domain-calculus",
        {"a": [Fraction(3, 2), 0], "r": Fraction(1, 1), "b": [0, 0], "R": "5/2"},
        "v1",
    )
    assert recheck(exact_boundary) is True


def test_symbolic_regularity_and_asymptotics_exact_checks():
    assert recheck(Certificate("symbolic-regularity", {"order_f": 3, "order_h": 2}, "v1")) is True
    assert recheck(Certificate("symbolic-regularity", {"order_f": 1, "order_h": 2}, "v1")) is False
    assert recheck(Certificate("symbolic-regularity", {"order_f": 2.0, "order_h": 1}, "v1")) is False

    assert recheck(
        Certificate(
            "asymptotics",
            {"numerator_degree": 1, "denominator_degree": 3, "leading_a": "3/2", "leading_b": 2},
            "v1",
        )
    ) is True
    assert recheck(
        Certificate(
            "asymptotics",
            {"numerator_degree": 2, "denominator_degree": 2, "leading_a": 1, "leading_b": 1},
            "v1",
        )
    ) is False
    assert recheck(
        Certificate(
            "asymptotics",
            {"numerator_degree": 0, "denominator_degree": 2, "leading_a": 1.0, "leading_b": 1},
            "v1",
        )
    ) is False


def test_critical_pairs_detects_root_and_inner_overlaps():
    non_overlapping = Certificate(
        "critical-pairs",
        {
            "rules": [
                {
                    "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                    "rhs": {"kind": "Var", "name": "x"},
                },
                {
                    "lhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "y"}]},
                    "rhs": {"kind": "Var", "name": "y"},
                },
            ]
        },
        "v1",
    )
    assert recheck(non_overlapping) is True

    overlapping = Certificate(
        "critical-pairs",
        {
            "rules": [
                {
                    "lhs": {
                        "kind": "App",
                        "head": "f",
                        "args": [
                            {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]}
                        ],
                    },
                    "rhs": {"kind": "Var", "name": "x"},
                },
                {
                    "lhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "y"}]},
                    "rhs": {"kind": "Var", "name": "y"},
                },
            ]
        },
        "v1",
    )
    assert recheck(overlapping) is False


def test_export_multistep_plan_to_commit_gate_and_mork(tmp_path):
    plan = Plan("multistep-export")
    plan.add_stmt(
        StmtNode(
            "a1",
            Stmt(shape=Shape("Sorted", (Var("xs"),))),
            evidence=Evidence(formal=Formal.KERNEL, env_hash="lean4:sha256:0000000000000000"),
        )
    )
    plan.add_stmt(
        StmtNode(
            "s1",
            Stmt(shape=Shape("Perm", (Var("xs"), Var("ys")))),
            evidence=Evidence(formal=Formal.NONE),
        )
    )
    plan.add_stmt(
        StmtNode(
            "goal",
            Stmt(shape=Shape("OutputsSorted", (Const("sort"), Var("xs"), Var("ys")))),
            evidence=Evidence(formal=Formal.NONE),
        )
    )
    plan.add_inst(MethodInstance("m1", "SortSpec", ["a1", "s1"], "goal"))

    db_path = tmp_path / "gate.sqlite"
    exported = export_plan_to_commit_gate_and_mork(
        plan,
        database_path=db_path,
        proof_id="proof-export-1",
        target_id="goal",
    )

    assert exported["accepted"] is True
    assert exported["revision"] == 1
    assert exported["event_hash"]
    assert len(exported["mork_commands"]) > 0
    assert any("proof-export-1" in cmd for cmd in exported["mork_commands"])
    assert "persistent-atp:rev-1:" in plan.stmts["goal"].provenance.producing_attempt
    assert "persistent-atp:rev-1:" in plan.insts["m1"].provenance.producing_attempt


def test_convert_search_result_produces_typed_residuals_and_quarantines_pln():
    search_output = {
        "proof_id": "proof-sum-even",
        "disposition": "budget-exhausted",
        "run_id": "run-42",
        "environment_hash": "lean4:sha256:abcd",
        "root_state_id": "s0",
        "pln_annotations": [{"confidence": 0.91, "note": "heuristic"}],
        "states": [
            {"state_id": "s0", "goal_text": "Even (sum_evens n)"},
            {
                "state_id": "s1",
                "goal_text": "Even (2 * k + sum_evens k)",
                "pln_fallback": {"score": 0.77},
            },
        ],
        "tactic_edges": [
            {
                "tactic_id": "t0",
                "source_state_id": "s0",
                "produced_goal_ids": ["s1"],
                "tactic_label": "induction n",
                "executor_result": "lean-accepted",
            }
        ],
        "obstructions": [
            {
                "state_id": "s1",
                "reason": "budget-exhausted",
                "detail": "step limit reached before closing inductive case",
                "subgoal": "Even (2 * k + sum_evens k)",
            }
        ],
    }

    converted = convert_search_result(search_output)
    assert converted.disposition == "budget-exhausted"
    assert len(converted.residuals) == 1
    assert converted.residuals[0].shape.head == "Even (2 * k + sum_evens k)"
    assert converted.residuals[0].critic_class == "overstrong target"
    assert converted.sharper_subgoals == ["Even (2 * k + sum_evens k)"]
    assert len(converted.quarantined_pln) == 2
    assert "quarantined_pln" in converted.plan.metadata
    for node in converted.plan.stmts.values():
        assert node.layer is Layer.SPECULATIVE
        assert node.evidence.formal is Formal.NONE
    for inst in converted.plan.insts.values():
        assert inst.layer is Layer.SPECULATIVE
