"""Lean 4 kernel integration boundary.

Real kernel calls need a pinned Lean 4 + mathlib revision; this module pins
the interface shape (env-hash, artifact refs, certificate re-checking) so the
included mock adapter can be used for deterministic tests and replaced by
RPC/CLI integration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from types import MappingProxyType
from typing import Any, Callable

from tpps.core.certificates import CertificateRecord, CertificateStatus
from tpps.core.evidence import Evidence
from tpps.core.stmt import App, Const, Term, Var, unify_exact

ENV_HASH = "mock-env-hash-0000"  # deterministic test environment identifier


@dataclass(frozen=True)
class KernelArtifact:
    system: str  # e.g. "lean4+mathlib"
    env_hash: str
    ref: str
    is_mock: bool = False


@dataclass(frozen=True)
class Certificate:
    procedure: str  # lpo | polyinterp | domain-calculus | symbolic-regularity | asymptotics
    payload: dict
    version: str = "1"


def _parse_exact_term(raw: Any) -> Term | None:
    if isinstance(raw, (Var, Const, App)):
        return raw
    if not isinstance(raw, dict):
        return None
    kind = raw.get("kind")
    if kind == "Var" and isinstance(raw.get("name"), str) and raw["name"]:
        return Var(raw["name"])
    if kind == "Const" and isinstance(raw.get("value"), str) and raw["value"]:
        return Const(raw["value"])
    if kind == "App" and isinstance(raw.get("head"), str) and raw["head"]:
        args_raw = raw.get("args", ())
        if not isinstance(args_raw, (list, tuple)):
            return None
        parsed_args = []
        for item in args_raw:
            t = _parse_exact_term(item)
            if t is None:
                return None
            parsed_args.append(t)
        return App(raw["head"], tuple(parsed_args))
    return None


def _lpo_gt(s: Term, t: Term, prec: dict[str, int]) -> bool:
    """Exact Lexicographic Path Ordering (all 3 LPO rules)."""
    if s == t:
        return False
    if isinstance(s, (Var, Const)):
        return False
    if not isinstance(s, App):
        return False
    # Rule 1: subterm dominance
    if any(arg == t or _lpo_gt(arg, t, prec) for arg in s.args):
        return True
    if not isinstance(t, App):
        return False
    if s.head not in prec or t.head not in prec:
        return False
    # Rule 2: f > g in precedence and s > all args of t
    if prec[s.head] > prec[t.head]:
        return all(_lpo_gt(s, targ, prec) for targ in t.args)
    # Rule 3: f == g, lexicographic extension on args
    if s.head == t.head and len(s.args) == len(t.args):
        for i, (sa, ta) in enumerate(zip(s.args, t.args)):
            if sa == ta:
                continue
            return _lpo_gt(sa, ta, prec) and all(
                _lpo_gt(s, t.args[j], prec) for j in range(i + 1, len(t.args))
            )
    return False


def _recheck_lpo(cert: Certificate) -> bool:
    p = cert.payload
    if not isinstance(p, dict):
        return False
    prec = p.get("precedence")
    if not isinstance(prec, dict) or not prec:
        return False
    if any(type(v) is not int or not isinstance(k, str) or not k for k, v in prec.items()):
        return False
    pairs = p.get("pairs")
    if pairs is None:
        if "lhs" not in p or "rhs" not in p:
            return False
        pairs = [{"lhs": p["lhs"], "rhs": p["rhs"]}]
    if not isinstance(pairs, (list, tuple)) or not pairs:
        return False
    for pair in pairs:
        if not isinstance(pair, dict):
            return False
        lhs = _parse_exact_term(pair.get("lhs"))
        rhs = _parse_exact_term(pair.get("rhs"))
        if lhs is None or rhs is None or not _lpo_gt(lhs, rhs, prec):
            return False
    return True


def _poly_add(a: dict[tuple[tuple[str, int], ...], int],
              b: dict[tuple[tuple[str, int], ...], int],
              sign: int = 1) -> dict[tuple[tuple[str, int], ...], int]:
    out = dict(a)
    for mon, coeff in b.items():
        val = out.get(mon, 0) + sign * coeff
        if val == 0:
            out.pop(mon, None)
        else:
            out[mon] = val
    return out


def _poly_mul(a: dict[tuple[tuple[str, int], ...], int],
              b: dict[tuple[tuple[str, int], ...], int]) -> dict[tuple[tuple[str, int], ...], int]:
    out: dict[tuple[tuple[str, int], ...], int] = {}
    for m1, c1 in a.items():
        for m2, c2 in b.items():
            exps: dict[str, int] = dict(m1)
            for var, power in m2:
                exps[var] = exps.get(var, 0) + power
            mon = tuple(sorted((v, e) for v, e in exps.items() if e > 0))
            val = out.get(mon, 0) + c1 * c2
            if val == 0:
                out.pop(mon, None)
            else:
                out[mon] = val
    return out


def _poly_pow(base: dict[tuple[tuple[str, int], ...], int], exp: int) -> dict[tuple[tuple[str, int], ...], int]:
    res: dict[tuple[tuple[str, int], ...], int] = {(): 1}
    for _ in range(exp):
        res = _poly_mul(res, base)
    return res


def _poly_compose(
    poly: dict[tuple[tuple[str, int], ...], int],
    env: dict[str, dict[tuple[tuple[str, int], ...], int]],
) -> dict[tuple[tuple[str, int], ...], int]:
    total: dict[tuple[tuple[str, int], ...], int] = {}
    for mon, coeff in poly.items():
        term_poly: dict[tuple[tuple[str, int], ...], int] = {(): coeff}
        for var, power in mon:
            term_poly = _poly_mul(term_poly, _poly_pow(env[var], power))
        total = _poly_add(total, term_poly)
    return total


def _shift_poly_ge_one(
    poly: dict[tuple[tuple[str, int], ...], int],
    var_names: set[str],
    extra_shifts: dict[str, int] | None = None,
) -> dict[tuple[tuple[str, int], ...], int]:
    """Substitute x_i = y_i + 1 (+ optional extra shift) into polynomial."""
    shifts = extra_shifts or {}
    env = {
        v: {((v, 1),): 1, (): 1 + shifts.get(v, 0)}
        for v in var_names
    }
    return _poly_compose(poly, env)


def _is_strictly_positive_shifted(shifted: dict[tuple[tuple[str, int], ...], int]) -> bool:
    """Sufficient certificate on y_i >= 0: all coeffs >= 0 and constant term >= 1."""
    if not shifted:
        return False
    if shifted.get((), 0) < 1:
        return False
    return all(coeff >= 0 for coeff in shifted.values())


def _parse_symbol_poly(spec: Any) -> tuple[int, dict[tuple[tuple[str, int], ...], int]] | None:
    if not isinstance(spec, dict):
        return None
    arity = spec.get("arity")
    terms = spec.get("terms")
    if type(arity) is not int or arity < 0 or not isinstance(terms, dict) or not terms:
        return None
    poly: dict[tuple[tuple[str, int], ...], int] = {}
    for key, coeff in terms.items():
        if type(coeff) is not int or not isinstance(key, str):
            return None
        exps: dict[str, int] = {}
        if key.strip():
            for part in key.split(","):
                part = part.strip()
                if "^" in part:
                    idx_s, pow_s = part.split("^", 1)
                    try:
                        idx, pw = int(idx_s), int(pow_s)
                    except ValueError:
                        return None
                else:
                    try:
                        idx, pw = int(part), 1
                    except ValueError:
                        return None
                if idx < 0 or idx >= arity or pw < 1:
                    return None
                vname = f"x{idx}"
                exps[vname] = exps.get(vname, 0) + pw
        mon = tuple(sorted(exps.items()))
        val = poly.get(mon, 0) + coeff
        if val == 0:
            poly.pop(mon, None)
        else:
            poly[mon] = val
    return arity, poly


def _term_to_poly(
    term: Term,
    interps: dict[str, tuple[int, dict[tuple[tuple[str, int], ...], int]]],
) -> dict[tuple[tuple[str, int], ...], int] | None:
    if isinstance(term, Var):
        return {((term.name, 1),): 1}
    if isinstance(term, Const):
        return {(): 1}
    if isinstance(term, App):
        if term.head not in interps:
            return None
        arity, poly = interps[term.head]
        if len(term.args) != arity:
            return None
        arg_polys = [_term_to_poly(a, interps) for a in term.args]
        if any(ap is None for ap in arg_polys):
            return None
        env = {f"x{i}": ap for i, ap in enumerate(arg_polys) if ap is not None}
        return _poly_compose(poly, env)
    return None


def _recheck_polyinterp(cert: Certificate) -> bool:
    """Sound, incomplete sufficient polynomial-interpretation verifier over N_{>=1}.

    Checks:
      1) Every symbol interpretation is >= 1 and strictly monotone in every
         argument on N_{>=1} (via x_i = y_i + 1 shift).
      2) P(lhs) - P(rhs) >= 1 on N_{>=1} (all shifted coeffs >= 0, const >= 1).
    """
    p = cert.payload
    if not isinstance(p, dict):
        return False
    raw_interps = p.get("interpretations")
    if not isinstance(raw_interps, dict) or not raw_interps:
        return False
    interps: dict[str, tuple[int, dict[tuple[tuple[str, int], ...], int]]] = {}
    for sym, spec in raw_interps.items():
        if not isinstance(sym, str) or not sym:
            return False
        parsed = _parse_symbol_poly(spec)
        if parsed is None:
            return False
        arity, poly = parsed
        arg_vars = {f"x{i}" for i in range(arity)}
        if not _is_strictly_positive_shifted(_shift_poly_ge_one(poly, arg_vars)):
            return False
        for i in range(arity):
            p_plus = _shift_poly_ge_one(poly, arg_vars, {f"x{i}": 1})
            p_base = _shift_poly_ge_one(poly, arg_vars)
            diff_i = _poly_add(p_plus, p_base, sign=-1)
            if not _is_strictly_positive_shifted(diff_i):
                return False
        interps[sym] = (arity, poly)

    pairs = p.get("pairs")
    if pairs is None:
        if "lhs" not in p or "rhs" not in p:
            return False
        pairs = [{"lhs": p["lhs"], "rhs": p["rhs"]}]
    if not isinstance(pairs, (list, tuple)) or not pairs:
        return False
    for pair in pairs:
        if not isinstance(pair, dict):
            return False
        lhs = _parse_exact_term(pair.get("lhs"))
        rhs = _parse_exact_term(pair.get("rhs"))
        if lhs is None or rhs is None:
            return False
        p_lhs = _term_to_poly(lhs, interps)
        p_rhs = _term_to_poly(rhs, interps)
        if p_lhs is None or p_rhs is None:
            return False
        diff = _poly_add(p_lhs, p_rhs, sign=-1)
        all_vars = {v for mon in diff for v, _ in mon}
        if not _is_strictly_positive_shifted(_shift_poly_ge_one(diff, all_vars)):
            return False
    return True


def _parse_exact_fraction(value: Any) -> Fraction | None:
    if type(value) is bool or isinstance(value, float):
        return None
    if isinstance(value, (int, Fraction)):
        return Fraction(value)
    if isinstance(value, str) and value.strip():
        if "." in value:
            # Parse decimal strings via exact Fraction
            try:
                return Fraction(value.strip())
            except ValueError:
                return None
        try:
            return Fraction(value.strip())
        except ValueError:
            return None
    return None


def _recheck_domain_calculus(cert: Certificate) -> bool:
    """Exact Fraction disk containment: R >= r >= 0 and |a - b|^2 <= (R - r)^2."""
    p = cert.payload
    if not isinstance(p, dict):
        return False
    a = p.get("a")
    b = p.get("b")
    if (
        not isinstance(a, (list, tuple)) or len(a) != 2
        or not isinstance(b, (list, tuple)) or len(b) != 2
    ):
        return False
    a_re = _parse_exact_fraction(a[0])
    a_im = _parse_exact_fraction(a[1])
    b_re = _parse_exact_fraction(b[0])
    b_im = _parse_exact_fraction(b[1])
    r = _parse_exact_fraction(p.get("r"))
    big_r = _parse_exact_fraction(p.get("R"))
    if any(v is None for v in (a_re, a_im, b_re, b_im, r, big_r)):
        return False
    assert a_re is not None and a_im is not None and b_re is not None and b_im is not None
    assert r is not None and big_r is not None
    if r < 0 or big_r < r:
        return False
    return (a_re - b_re) ** 2 + (a_im - b_im) ** 2 <= (big_r - r) ** 2


def _recheck_symbolic_regularity(cert: Certificate) -> bool:
    """Exact integer zero/pole multiplicity check: order_f >= order_h >= 0."""
    p = cert.payload
    if not isinstance(p, dict):
        return False
    order_f = p.get("order_f")
    order_h = p.get("order_h")
    if type(order_f) is not int or type(order_h) is not int:
        return False
    return order_f >= order_h >= 0


def _recheck_asymptotics(cert: Certificate) -> bool:
    """Exact rational/integer degree dominance: denominator_degree > numerator_degree >= 0."""
    p = cert.payload
    if not isinstance(p, dict):
        return False
    num_deg = p.get("numerator_degree")
    den_deg = p.get("denominator_degree")
    if type(num_deg) is not int or type(den_deg) is not int:
        return False
    if num_deg < 0 or den_deg <= num_deg:
        return False
    a_bound = _parse_exact_fraction(p.get("leading_a", 0))
    b_bound = _parse_exact_fraction(p.get("leading_b", 1))
    if a_bound is None or b_bound is None:
        return False
    return a_bound >= 0 and b_bound > 0


def _rename_vars(term: Term, suffix: str) -> Term:
    if isinstance(term, Var):
        return Var(f"{term.name}{suffix}")
    if isinstance(term, App):
        return App(term.head, tuple(_rename_vars(a, suffix) for a in term.args))
    return term


def _nonvar_subterms(term: Term, path: tuple[int, ...] = ()) -> list[tuple[tuple[int, ...], App]]:
    out: list[tuple[tuple[int, ...], App]] = []
    if isinstance(term, App):
        out.append((path, term))
        for idx, arg in enumerate(term.args):
            out.extend(_nonvar_subterms(arg, (*path, idx)))
    return out


def _recheck_critical_pairs(cert: Certificate) -> bool:
    """Enumerate all first-order overlaps under variable renaming; accept iff none."""
    p = cert.payload
    if not isinstance(p, dict):
        return False
    rules_raw = p.get("rules")
    if not isinstance(rules_raw, (list, tuple)) or not rules_raw:
        return False
    rules: list[tuple[Term, Term]] = []
    for item in rules_raw:
        if not isinstance(item, dict):
            return False
        lhs = _parse_exact_term(item.get("lhs"))
        rhs = _parse_exact_term(item.get("rhs"))
        if lhs is None or rhs is None or isinstance(lhs, Var):
            return False
        rules.append((lhs, rhs))

    for i, (lhs_i, _) in enumerate(rules):
        r_lhs_i = _rename_vars(lhs_i, f"_L{i}")
        for j, (lhs_j, _) in enumerate(rules):
            r_lhs_j = _rename_vars(lhs_j, f"_R{j}")
            for path, sub in _nonvar_subterms(r_lhs_i):
                if i == j and path == ():
                    continue
                if unify_exact(sub, r_lhs_j) is not None or unify_exact(r_lhs_j, sub) is not None:
                    return False
    return True


_RECHECKERS: dict[str, Callable[[Certificate], bool]] = {
    "lpo": _recheck_lpo,
    "polyinterp": _recheck_polyinterp,
    "domain-calculus": _recheck_domain_calculus,
    "symbolic-regularity": _recheck_symbolic_regularity,
    "asymptotics": _recheck_asymptotics,
    "critical-pairs": _recheck_critical_pairs,
}
RECHECKERS = MappingProxyType(_RECHECKERS)


def has_rechecker(procedure: str) -> bool:
    return procedure in _RECHECKERS


def recheck(cert: Certificate) -> bool:
    """Re-check a certificate only when an exact verifier is registered."""
    fn = _RECHECKERS.get(cert.procedure)
    if fn is None:
        return False
    return fn(cert)


def recheck_certificate_record(record: CertificateRecord) -> bool:
    """Re-run the registered verifier over a stored certificate payload."""
    return (
        isinstance(record, CertificateRecord)
        and record.status is CertificateStatus.VERIFIED
        and bool(record.certificate_id.strip())
        and bool(record.verifier_id.strip())
        and bool(record.verifier_version.strip())
        and bool(record.artifact_ref.strip())
        and isinstance(record.payload, dict)
        and recheck(Certificate(
            record.procedure, record.payload, record.verifier_version))
    )


@dataclass
class KernelInterface:
    """Mock kernel: pass/fail + artifact hash."""

    env_hash: str = ENV_HASH
    theorems: dict[str, bool] = field(default_factory=dict)
    elaborators: dict[str, Callable] = field(default_factory=dict)
    erasure_map: dict[str, str] = field(default_factory=dict)  # schema -> kernel decl

    def check_theorem(self, ref: str) -> tuple[bool, KernelArtifact]:
        ok = self.theorems.get(ref, False)
        is_mock = self.env_hash == ENV_HASH or self.env_hash.startswith("mock-")
        return ok, KernelArtifact("lean4+mathlib", self.env_hash, ref, is_mock=is_mock)

    def elaborate(self, schema_id: str, prem_proofs: list[str],
                  obl_proofs: list[str], certs: list[Certificate]) -> str:
        fn = self.elaborators.get(schema_id)
        if fn is None:
            return f"(by {schema_id} {' '.join(prem_proofs)} {' '.join(obl_proofs)})"
        return fn(prem_proofs, obl_proofs, certs)

    def discharge_batch(self, stmts: list[str]) -> dict[str, bool]:
        """Batch obligation discharge."""
        return {s: False for s in stmts}


def replay_evidence(
    cert_record: CertificateRecord | None = None,
) -> Evidence:
    """Return evidence from a verified certificate.

    ``KernelArtifact`` is an output reference, not proof that replay ran or
    succeeded. Kernel evidence remains unavailable until a replay adapter
    returns independently checked replay evidence.
    """
    if cert_record is not None and recheck_certificate_record(cert_record):
        return cert_record.to_evidence()
    return Evidence()

