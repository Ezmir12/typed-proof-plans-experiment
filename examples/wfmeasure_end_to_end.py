"""Executable end-to-end walkthrough of Typed Proof Plans using WFMeasure."""

from __future__ import annotations

import tempfile
from pathlib import Path

from tpps.adapters.persistent_atp import export_plan_to_commit_gate_and_mork
from tpps.adapters.render import Register, render
from tpps.core.closure import close_plan
from tpps.core.evidence import Evidence, Formal, is_closed
from tpps.core.plan import MethodInstance, Plan, Provenance, Role, StmtNode
from tpps.core.stmt import Const, Shape, Stmt, Var
from tpps.core.typecheck import check_plan
from tpps.examples import example_registry


def main() -> None:
    registry = example_registry()
    requirement = Evidence(formal=Formal.KERNEL, env_hash="lean4:sha256:example")

    # 1. Failure case: Decreases(m, R) alone without WF(O) or obligations is rejected.
    incomplete = Plan("wfmeasure-incomplete")
    incomplete.add_stmt(StmtNode("dec", Stmt(shape=Shape("Decreases", (Const("m"), Const("R")), sort="TRS"))))
    incomplete.add_stmt(StmtNode("term", Stmt(shape=Shape("Terminates", (Const("R"),), sort="TRS"))))
    incomplete.add_inst(MethodInstance("e0", "WFMeasure", ["dec"], "term"))
    bad_report = check_plan(incomplete, registry)
    print("=== 1. Incomplete Plan (Missing Premise & Obligations) ===")
    print("typecheck ok:", bad_report.ok)
    print("diagnostic:", bad_report.diagnostic)

    # 2. Well-typed plan with open obligations (speculative / unproved).
    plan = Plan("wfmeasure-termination")
    plan.add_stmt(StmtNode(
        "dec",
        Stmt(shape=Shape("Decreases", (Const("m"), Const("R")), sort="TRS")),
        evidence=Evidence(formal=Formal.KERNEL, env_hash="sha256:" + "1" * 64),
        provenance=Provenance(producing_attempt="measure-check"),
    ))
    plan.add_stmt(StmtNode(
        "wf",
        Stmt(shape=Shape("WF", (Const("NatLt"),), sort="Ordering")),
        evidence=Evidence(formal=Formal.KERNEL, env_hash="sha256:" + "2" * 64),
        provenance=Provenance(producing_attempt="well-founded-nat"),
    ))
    plan.add_stmt(StmtNode(
        "o_bounded",
        Stmt(shape=Shape("Bounded", (Const("R"), Var("U")), sort="TRS")),
        evidence=Evidence(),  # open obligation
    ))
    plan.add_stmt(StmtNode(
        "o_noremove",
        Stmt(shape=Shape("NoRemove", (Const("R"),), sort="TRS")),
        evidence=Evidence(),  # open obligation
    ))
    plan.add_stmt(StmtNode(
        "o_productive",
        Stmt(shape=Shape("Productive", (Const("R"),), sort="TRS")),
        evidence=Evidence(),  # open obligation
    ))
    plan.add_stmt(StmtNode(
        "term",
        Stmt(shape=Shape("Terminates", (Const("R"),), sort="TRS")),
        evidence=Evidence(),
    ))
    plan.roles.extend([
        Role("m", "RankingFunction"),
        Role("U", "Invariant"),
    ])
    plan.add_inst(MethodInstance(
        id="apply-wfmeasure",
        schema_ref="WFMeasure",
        premises=["dec", "wf"],
        conclusion="term",
        obligations=["o_bounded", "o_noremove", "o_productive"],
    ))

    report = check_plan(plan, registry)
    open_closure = close_plan(plan, registry)
    print("\n=== 2. Well-Typed Plan with Open Obligations ===")
    print("typecheck ok:", report.ok)
    print("target closed?:", is_closed(open_closure.evidence["term"], requirement))
    print("open nodes:", sorted(open_closure.open_nodes))

    # 3. Discharge obligations with kernel evidence and re-evaluate closure.
    verified_ev = Evidence(formal=Formal.KERNEL, env_hash="sha256:" + "a" * 64)
    for oid in ("o_bounded", "o_noremove", "o_productive"):
        plan.stmts[oid].evidence = verified_ev

    closed_closure = close_plan(plan, registry)
    target_ev = closed_closure.evidence["term"]
    print("\n=== 3. Obligations Discharged (Fixture Schema Keeps Formal.NONE) ===")
    print("target formal level:", target_ev.formal.name)
    print("target closed?:", is_closed(target_ev, requirement))
    print("open nodes:", sorted(closed_closure.open_nodes))
    print("annotated render:\n" + render(plan, "term", requirement, Register.ANNOTATED))

    # 4. Export to persistent-atp CommitGate + MORK (requires --extra commit-gate).
    with tempfile.TemporaryDirectory() as tmp:
        exported = export_plan_to_commit_gate_and_mork(
            plan,
            database_path=Path(tmp) / "gate.sqlite",
            proof_id="proof-wfmeasure-1",
            target_id="term",
        )
        print("=== 4. CommitGate & MORK Export ===")
        print("accepted:", exported["accepted"], "revision:", exported["revision"])
        print("mork_commands_count:", len(exported["mork_commands"]))
        for cmd in exported["mork_commands"][:4]:
            print(" ", cmd)


if __name__ == "__main__":
    main()
