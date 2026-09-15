#!/usr/bin/env python3
"""Exercise the certificate input domain with the two public demo keys.

A malformed candidate must exit 2, a readable invalid integer candidate must
exit 1, and an exact integral-float copy of a valid certificate must still
exit 0.  A crash or missing reference tree is not a successful negative test.
The tests inspect saved mutations before calling the real CLI, then exercise
its library entry points separately so the driver's checks cannot hide a
library bypass.  No ground-truth fields or campaign data are read.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import warnings
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(os.path.dirname(__file__)))
DEMOS = ("haetae120_d1", "haetae260_d0")
VERDICTS = {0: "PASS", 1: "FAIL", 2: "CANNOT READ"}


class Results:
    def __init__(self):
        self.rows = []

    def check(self, name, action):
        row = {"name": name, "ok": False}
        try:
            # Numeric conversion warnings are failures, even when the eventual
            # verdict happens to be a rejection for another reason.
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                detail = action()
            row["ok"] = True
            if detail is not None:
                row["detail"] = detail
        except Exception as exc:
            row["error"] = "%s: %s" % (type(exc).__name__, exc)
            print("  FAIL %s: %s" % (name, row["error"]))
        self.rows.append(row)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def raises(kind, call):
    try:
        call()
    except kind:
        return
    raise AssertionError("expected %s" % kind.__name__)


def identical(a, b):
    """Exact dtype, shape, and value equality, without a float64 conversion."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind in "fc":
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)


def save_checked(path, fields):
    """Verify the stored field types, shapes, and values before running a case.

    Object arrays are deliberately unsupported.  Inspect their NPY header,
    without enabling pickle to load their data, and require the normal reader
    to reject them.  The verifier must also reject at that boundary.
    """
    np.savez(path, **fields)
    with np.load(path, allow_pickle=False) as saved:
        require(set(saved.files) == set(fields), "saved field names changed")
        for name, expected in fields.items():
            if expected.dtype.hasobject:
                with zipfile.ZipFile(path) as archive:
                    with archive.open(name + ".npy") as member:
                        version = np.lib.format.read_magic(member)
                        require(version == (1, 0), "unexpected object NPY header")
                        shape, _, dtype = np.lib.format.read_array_header_1_0(member)
                require(shape == expected.shape and dtype == expected.dtype,
                        "object-array header mutation did not persist")
                raises(ValueError, lambda: saved[name])
            else:
                require(identical(saved[name], expected),
                        "saved %s differs from the requested mutation" % name)


def cli_case(verify, public_key, candidate, expected_rc, diagnostic=None,
             outside=None):
    process = subprocess.run(
        [sys.executable, verify, "--pk", public_key, "--candidate", candidate],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    output = process.stdout + process.stderr
    require(process.returncode == expected_rc,
            "exit %d, expected %d; %s" % (process.returncode, expected_rc, output))
    verdicts = re.findall(r"\[verify\] RESULT: (PASS|FAIL|CANNOT READ)\b", output)
    require(verdicts == [VERDICTS[expected_rc]], "wrong terminal verdict: " + output)
    require("Traceback" not in output and "Warning:" not in output,
            "unexpected exception or warning: " + output)
    if diagnostic:
        require(re.search(diagnostic, output, re.I), "wrong rejection reason: " + output)
    if expected_rc == 0:
        require("NEGATIVE CONTROL fired: both corruptions rejected" in output,
                "positive control did not run the negative controls")
    if outside is not None:
        counts = re.findall(r"legal alphabet\s*:\s*(?:HOLDS|FAILS)\s+(\d+) of", output)
        require(counts and int(counts[0]) == outside,
                "wrong original-candidate outside count: " + output)
    return {"exit_code": process.returncode, "verdict": verdicts[0]}


def conversion_tests(results, pk):
    lo, hi = -(1 << 63), (1 << 63) - 1
    good = [
        ("int64 bounds", np.array([lo, hi], dtype=np.int64), [lo, hi]),
        ("uint64 upper valid", np.array([hi], dtype=np.uint64), [hi]),
        ("float64 bounds", np.array([float(lo), np.nextafter(float(1 << 63), -np.inf)]),
         [lo, (1 << 63) - 1024]),
    ]
    for dtype in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16,
                  np.uint32, np.uint64, np.float16, np.float32, np.float64,
                  np.longdouble, ">i8", ">f8"):
        good.append(("small " + str(dtype), np.array([0, 1], dtype=dtype), [0, 1]))
    for name, value, expected in good:
        def check(value=value, expected=expected):
            out = pk.exact_integers(value, "test")
            require(out.dtype == np.int64 and out.shape == value.shape,
                    "conversion changed shape or output dtype")
            require([int(x) for x in out.flat] == expected, "conversion changed a value")
        results.check("conversion/" + name, check)
    bad = [
        ("uint64 first overflow", np.array([1 << 63], dtype=np.uint64)),
        ("uint64 max", np.array([(1 << 64) - 1], dtype=np.uint64)),
        ("float upper", np.array([float(1 << 63)])),
        ("float below lower", np.array([np.nextafter(float(lo), -np.inf)])),
        ("float 2pow64", np.array([float(1 << 64)])),
        ("fractional", np.array([0.25])), ("nan", np.array([np.nan])),
        ("infinity", np.array([np.inf])), ("negative infinity", np.array([-np.inf])),
        ("object", np.array([1], dtype=object)), ("complex", np.array([1 + 0j])),
        ("bool", np.array([True])), ("string", np.array(["1"])),
        ("structured", np.array([(1,)], dtype=[("x", "i8")])),
        ("datetime", np.array(["2000-01-01"], dtype="datetime64[D]")),
        ("timedelta", np.array([1], dtype="timedelta64[D]")),
        ("ragged", [[1], [1, 2]]), ("huge Python integer", [1 << 100]),
    ]
    for name, value in bad:
        results.check("conversion/reject " + name,
                      lambda value=value: raises(pk.NotIntegral,
                          lambda: pk.exact_integers(value, "test")))


def shape_cases(a):
    return [
        ("extra row", np.concatenate((a, np.zeros((1, a.shape[1]), dtype=a.dtype)))),
        ("missing row", a[:-1]), ("flat", a.reshape(-1)),
        ("scalar", np.array(0, dtype=a.dtype)), ("empty", a[:0]),
        ("wrong width", a[:, :-1]), ("extra dimension", a[None, :, :]),
    ]


def test_demo(results, root, tmp, demo, pk, params):
    base = os.path.join(root, "data", "demo", demo)
    public_key, cert = base + ".pk", base + ".cert.npz"
    with np.load(cert, allow_pickle=False) as saved:
        # Read ONLY the candidate fields, even if an input also has *_true.
        original = {name: saved[name] for name in ("s1", "s2")}
    with open(public_key, "rb") as handle:
        packed = handle.read()
    ps = params.resolve(2 if demo == DEMOS[0] else 5)
    checker = pk.make_checker(ps, packed)
    verify = os.path.join(root, "analysis", "verify.py")
    cases = [("original", original, 0, None, 0)]
    for dtype in (np.float64, ">i2"):
        fields = {name: a.astype(dtype) for name, a in original.items()}
        for name, a in fields.items():
            require(a.dtype != original[name].dtype, "representation mutation did not land")
            require(all(x.item() == y.item() for x, y in zip(a.flat, original[name].flat)),
                    "representation-only mutation changed a value")
        cases.append(("integral representation " + str(dtype), fields, 0, None, 0))
    wrapped = {name: a.astype(np.uint64) for name, a in original.items()}
    negative_count = 0
    for name, a in wrapped.items():
        for x, old in zip(a.flat, original[name].flat):
            require(int(x) == int(old) % (1 << 64), "uint64 mutation changed unexpectedly")
            negative_count += int(old < 0)
    require(negative_count > 0, "unsigned-wrap exploit needs negative coefficients")
    cases.append(("uint64 wrap", wrapped, 2, "int64", None))

    for field in ("s1", "s2"):
        a = original[field]
        zeros = np.argwhere(a == 0)
        require(zeros.size > 0, "fractional test needs a zero coefficient")
        index = tuple(int(x) for x in zeros[0])
        clip = ps.s1_clip if field == "s1" else ps.s2_clip
        numeric = [
            ("fractional", 0.25, np.float64, 2, "integer"),
            ("nan", np.nan, np.float64, 2, "finite"),
            ("infinity", np.inf, np.float64, 2, "finite"),
            ("negative infinity", -np.inf, np.float64, 2, "finite"),
            ("float upper", float(1 << 63), np.float64, 2, "int64"),
            ("float below lower", np.nextafter(float(-(1 << 63)), -np.inf),
             np.float64, 2, "int64"),
            ("float 2pow64", float(1 << 64), np.float64, 2, "int64"),
            ("int64 min", -(1 << 63), np.int64, 1, None),
            ("int64 max", (1 << 63) - 1, np.int64, 1, None),
            ("above alphabet", clip + 1, np.int64, 1, None),
            ("below alphabet", -clip - 1, np.int64, 1, None),
        ]
        for label, value, dtype, rc, diagnostic in numeric:
            fields = dict(original)
            fields[field] = a.astype(dtype)
            fields[field][index] = value
            require(fields[field][index] != a[index], "numeric mutation did not land")
            cases.append((field + " " + label, fields, rc, diagnostic, 1 if rc == 1 else None))
        for label, malformed in shape_cases(a):
            fields = dict(original)
            fields[field] = malformed
            require(malformed.shape != a.shape, "shape mutation did not land")
            cases.append((field + " " + label, fields, 2, "shape|needs s1", None))
        for label, dtype in (("bool", np.bool_), ("complex", np.complex128),
                             ("string", "U3"), ("object", object),
                             ("timedelta", "timedelta64[D]")):
            fields = dict(original)
            fields[field] = a.astype(dtype)
            require(fields[field].dtype != a.dtype, "dtype mutation did not land")
            cases.append((field + " " + label, fields, 2, "dtype|object arrays", None))
        fields = dict(original)
        del fields[field]
        cases.append(("missing " + field, fields, 2, "has no '%s'" % field, None))

    for number, (label, fields, rc, diagnostic, outside) in enumerate(cases):
        path = os.path.join(tmp, "%s-%d.npz" % (demo, number))
        save_checked(path, fields)
        results.check(demo + "/CLI/" + label,
                      lambda path=path, rc=rc, diagnostic=diagnostic, outside=outside:
                          cli_case(verify, public_key, path, rc, diagnostic, outside))
    path = os.path.join(tmp, demo + "-not-an-archive.npz")
    with open(path, "wb") as handle:
        handle.write(b"not a numpy archive\n")
    results.check(demo + "/CLI/not an archive",
                  lambda: cli_case(verify, public_key, path, 2))

    # Direct library calls close the surplus-row bypass hidden by the CLI's
    # existing shape check.  A sentinel also proves illegal inputs never call
    # the syndrome function through is_certificate.
    class NoArithmetic:
        def pk_zero(self, *args):
            raise AssertionError("invalid candidate reached syndrome arithmetic")

    a, b = original["s1"], original["s2"]
    results.check(demo + "/library/valid certificate",
                  lambda: require(pk.is_certificate(checker, ps, a, b), "valid key rejected"))
    for field in ("s1", "s2"):
        source = original[field]
        malformed = shape_cases(source) + [
            ("ragged", [[1], [1, 2]]), ("object", source.astype(object)),
            ("complex", source.astype(np.complex128)), ("bool", source.astype(bool)),
            ("string", source.astype("U3")),
            ("timedelta", source.astype("timedelta64[D]")),
        ]
        for label, bad in malformed:
            x, y = (bad, b) if field == "s1" else (a, bad)
            def check(x=x, y=y):
                require(not pk.in_alphabet(ps, x, y), "bad shape/dtype is in alphabet")
                require(not pk.is_certificate(NoArithmetic(), ps, x, y),
                        "bad shape/dtype is a certificate")
            results.check(demo + "/library/" + field + " " + label, check)
            results.check(demo + "/residual/" + field + " " + label,
                          lambda x=x, y=y: raises(ValueError,
                              lambda: checker.residual(x, y)))
            results.check(demo + "/pk_zero/" + field + " " + label,
                          lambda x=x, y=y: raises(ValueError,
                              lambda: checker.pk_zero(x, y)))
        for value in (-(1 << 63), (1 << 63) - 1):
            x, y = a.astype(np.int64), b.astype(np.int64)
            target = x if field == "s1" else y
            target[0, 0] = value
            def check(x=x, y=y):
                require(not pk.in_alphabet(ps, x, y), "int64 extreme is in alphabet")
                require(not pk.is_certificate(NoArithmetic(), ps, x, y),
                        "int64 extreme is a certificate")
            results.check(demo + "/library/" + field + " extreme " + str(value), check)
            results.check(demo + "/residual/" + field + " extreme " + str(value),
                          lambda x=x, y=y: require(
                              np.array_equal(checker.residual(x, y),
                                             checker.residual(x % pk.Q, y % pk.Q)),
                              "syndrome differs on congruent integer candidates"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", default=HERE,
                        help="artifact checkout to test; defaults to this script's tree")
    parser.add_argument("--json", help="also write per-case machine-readable results")
    args = parser.parse_args(argv)
    root = os.path.abspath(args.artifact_root)
    for demo in DEMOS:
        for suffix in (".pk", ".cert.npz"):
            path = os.path.join(root, "data", "demo", demo + suffix)
            if not os.path.isfile(path):
                sys.stderr.write("MISSING INPUT %s -- run `make demokey` first. "
                                 "This is not a failed check.\n" % path)
                return 2
    sys.path.insert(0, os.path.join(root, "analysis"))
    import pk
    import params
    results = Results()
    conversion_tests(results, pk)
    try:
        with tempfile.TemporaryDirectory(prefix="reject_malformed_") as tmp:
            for demo in DEMOS:
                test_demo(results, root, tmp, demo, pk, params)
    except Exception as exc:
        # An unavailable checker or a failed mutation invalidates the suite;
        # it cannot stand in for a negative candidate verdict.
        results.rows.append({"name": "suite setup", "ok": False,
                             "error": "%s: %s" % (type(exc).__name__, exc)})
        print("  FAIL suite setup: %s" % exc)
    failed = sum(not row["ok"] for row in results.rows)
    report = {"artifact_root": root, "python": sys.version.split()[0],
              "numpy": np.__version__, "cases": results.rows,
              "passed": len(results.rows) - failed, "failed": failed}
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    print("%d of %d cases behaved as required." % (report["passed"], len(results.rows)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
