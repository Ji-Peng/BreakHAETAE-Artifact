#!/usr/bin/env python3
"""Check the recipe's evidence boundary with small deterministic profiles.

These controls exercise the actual quantizer and arc code on moduli 17 and
18.  They do not repeat the full seven-row enumeration that `make audit`
runs after them.  Positive S2 cases prevent an always-UNRESOLVED stub from
passing; negative cases prevent missing metadata or V alone from becoming a
certificate.  No signing, secret input, or model-result file is needed.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "analysis"))
import audit_recipe as recipe


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def small_profile(branch, pilot="candidate p", instantiated=True, defective=False):
    if defective:
        # Reuse an existing tie-rule registration with an explicitly synthetic
        # small modulus; this is not an alternative HAETAE parameter set.
        return ("HAETAE-120", 18, 4, 4, branch, pilot, instantiated)
    return ("synthetic-identity", 17, None, None, branch, pilot, instantiated)


def profile_case(args, expected_status, expected_v):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        status, violations, arc = recipe.audit(*args, verbose=True)
    text = output.getvalue()
    require(status == expected_status, "status %r, expected %r" % (status, expected_status))
    require(violations == expected_v, "enumeration changed: V=%r" % violations)
    require(arc == ("FAIL" if expected_v else "pass"), "wrong arc diagnostic")
    require("V = #{r" in text and "=> " + status in text, "actual diagnostics missing")
    if status == "S2-ABSENT":
        require("supplied" in text and "branch-correlated" in text,
                "S2 is not scoped to the supplied profile and pilot class")
    else:
        require("not verified" in text or "withheld" in text,
                "unresolved status does not name its evidence limit")
    for retired in ("-- discarded", "no carrier:", "witnessed by V and P",
                    "readout AND carrier", "=> LEAKY", "=> SAFE"):
        require(retired not in text, "retired inference still printed: " + retired)
    return {"status": status, "V": violations, "arc": arc}


def summary_case(quiet):
    saved_rows, saved_argv = recipe.SCHEMES, sys.argv
    rows = [
        ("ML-DSA-44", 17, None, None, True, "p", True),
        ("ML-DSA-65", 17, None, None, False, None, True),
        ("ML-DSA-87", 17, None, None, None, None, True),
        ("BLISS", 17, None, None, True, "p", False),
        ("HAETAE-120", 18, 4, 4, False, None, True),
        ("HAETAE-180", 18, 4, 4, True, "p", True),
        ("HAETAE-260", 18, 4, 4, None, None, True),
    ]
    expected = {
        "ML-DSA-44": (0, "UNRESOLVED"), "ML-DSA-65": (0, "S2-ABSENT"),
        "ML-DSA-87": (0, "UNRESOLVED"), "BLISS": (0, "UNRESOLVED"),
        "HAETAE-120": (12, "S2-ABSENT"), "HAETAE-180": (12, "UNRESOLVED"),
        "HAETAE-260": (12, "UNRESOLVED"),
    }
    output = io.StringIO()
    try:
        recipe.SCHEMES = rows
        sys.argv = ["audit_recipe.py"] + (["--quiet"] if quiet else [])
        with contextlib.redirect_stdout(output):
            require(recipe.main() == 0, "completed diagnostics did not exit zero")
    finally:
        recipe.SCHEMES, sys.argv = saved_rows, saved_argv
    text = output.getvalue()
    found = {}
    pattern = r"^(ML-DSA-\d+|HAETAE-\d+|BLISS)\s+(\d+)\s+(?:pass|FAIL|n/a)\s+(S2-ABSENT|UNRESOLVED)$"
    for match in re.finditer(pattern, text, re.M):
        require(match.group(1) not in found, "duplicate summary row")
        found[match.group(1)] = (int(match.group(2)), match.group(3))
    require(found == expected, "summary is not derived from the supplied rows: %r" % found)
    require("not a proof checker" in text, "proof-checker limit omitted")
    require("D4" in text and "public" in text and "kernel" in text,
            "unverified proof/witness obligations omitted")
    for retired in ("-> SAFE", "-> LEAKY", "no carrier", "NO carrier",
                    "independently necessary", "fixes the ideal law", "-- discarded"):
        require(retired not in text, "retired inference in summary: " + retired)
    return {"rows": len(found), "quiet": quiet}


def documentation_case():
    text = (HERE / "README.md").read_text(encoding="utf-8")
    for current in ("S2-ABSENT", "UNRESOLVED", "not a proof checker"):
        require(current in text, "README omits current contract: " + current)
    for retired in ("ML-DSA exits SAFE and HAETAE exits LEAKY",
                    "exits SAFE because it hashes", "two independent factors"):
        require(retired not in text, "README still claims: " + retired)
    require("Z_m-linear" not in (recipe.self_dual_labels.__doc__ or ""),
            "label helper still asserts reconstruction linearity")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", help="also write per-case results")
    args = parser.parse_args(argv)
    cases = [
        ("identity is not S1", lambda: profile_case(small_profile(True), "UNRESOLVED", 0)),
        ("missing pilot is not S2", lambda: profile_case(small_profile(True, pilot=None), "UNRESOLVED", 0)),
        ("unknown branch is not absent", lambda: profile_case(small_profile(None), "UNRESOLVED", 0)),
        ("integer zero is not explicit False", lambda: profile_case(small_profile(0), "UNRESOLVED", 0)),
        ("S2 positive identity", lambda: profile_case(small_profile(False, pilot=None), "S2-ABSENT", 0)),
        ("S2 independent of V", lambda: profile_case(small_profile(False, defective=True), "S2-ABSENT", 12)),
        ("nonzero V is not D4", lambda: profile_case(small_profile(True, defective=True), "UNRESOLVED", 12)),
        ("uninstantiated nonzero V", lambda: profile_case(small_profile(True, instantiated=False, defective=True), "UNRESOLVED", 12)),
        ("uninstantiated no-branch profile", lambda: profile_case(small_profile(False, instantiated=False), "UNRESOLVED", 0)),
        ("unknown instantiation", lambda: profile_case(small_profile(False, instantiated=None), "UNRESOLVED", 0)),
        ("omitted instantiation", lambda: profile_case(small_profile(False)[:-1], "UNRESOLVED", 0)),
        ("quiet summary follows rows", lambda: summary_case(True)),
        ("verbose summary follows rows", lambda: summary_case(False)),
        ("documentation matches contract", documentation_case),
    ]
    results = []
    for name, action in cases:
        row = {"name": name, "ok": False}
        try:
            row["detail"] = action()
            row["ok"] = True
        except Exception as exc:
            row["error"] = "%s: %s" % (type(exc).__name__, exc)
            print("FAIL %s: %s" % (name, row["error"]))
        results.append(row)
    failed = sum(not r["ok"] for r in results)
    report = {"passed": len(results) - failed, "failed": failed, "cases": results}
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Recipe evidence-boundary controls: %d/%d passed" % (report["passed"], len(results)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
