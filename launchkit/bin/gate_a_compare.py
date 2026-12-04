#!/usr/bin/env python3
"""Gate A: compare a kit run of the historical input against the preserved reference.

    python -I gate_a_compare.py --run <gate-A run root> [--out <dir>|-]
    python -I gate_a_compare.py --self-test [--out -]     # reference vs itself: data checks only

Run on a login node under the pinned stack (see docs/GATE_A_SPEC.md); about 25 MB is read.
Writes only <out>/GATE_A_REPORT.{json,md} (default <run>/provenance/gate_a/, which must not exist).

PASS requires every gated check. Equality is BITWISE (byte views; NaN payloads included);
there is no numerical tolerance. Any gated failure -> FAIL -> STOP, return evidence to the PI.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import fitsio
import h5py
import numpy as np

HOMES = ("/global/homes/", "/global/u1/", "/global/u2/")
H5_FILES = ["processed-spectra-16-383.h5", "processed-spectra-16-384.h5"]
CAT_FILES = ["dlacat-v2.8.5-mockcat-174-175.fits", "dlacat-v2.8.5-mockcat-175-176.fits"]
DET_FULL = ["target_ids", "z_qsos", "snrs", "snrs_blue", "log_likelihoods_no_dla", "log_priors_no_dla",
            "log_posteriors_no_dla", "log_priors_dla", "min_z_dlas", "max_z_dlas"]
DET_ONE_DLA = {"log_likelihoods_dla": np.s_[:, 0], "log_posteriors_dla": np.s_[:, 0],
               "sample_log_likelihoods_dla": np.s_[:, :, 0]}
RECORD_ONLY_H5 = ["MAP_z_dlas", "MAP_log_nhis", "z_dla_errs", "log_nhi_errs", "detection_flags",
                  "model_posteriors", "p_dlas", "p_no_dlas", "base_sample_inds"]
CAT_DET = ["Z_QSO", "SNR_FOREST", "SNR_REDSIDE", "LOGP_NULL"]
FALLBACK = "Could not load the compiled C Voigt extension"
HARD_ERRORS = re.compile(r"traceback|memoryerror|oom-kill|segmentation fault", re.I)
BASELINE_SKIP = {"CODE_COMMIT", "CODE_BRANCH", "CODE_DIRTY", "OUTDIR"}
BASELINE_REALPATH = {"MOCKDIR", "QSOCAT"}


def pins(kit_root):
    out = {}
    for line in open(os.path.join(kit_root, "pins.env")):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def kv(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            line = line.rstrip("\n")
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k] = v
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def bitwise_rows(a, b):
    """Per-row bitwise equality of two arrays with identical dtype and shape."""
    a = np.ascontiguousarray(a)
    b = np.ascontiguousarray(b)
    av = a.view(np.uint8).reshape(a.shape[0], -1)
    bv = b.view(np.uint8).reshape(b.shape[0], -1)
    return np.all(av == bv, axis=1)


class Report:
    def __init__(self):
        self.checks = []

    def add(self, cid, gated, ok, detail):
        self.checks.append({"id": cid, "gated": gated, "pass": bool(ok), "detail": detail})
        tag = ("PASS" if ok else "FAIL") if gated else "INFO"
        print(f"  [{tag}] {cid}: {detail}")

    def verdict(self):
        return "PASS" if all(c["pass"] for c in self.checks if c["gated"]) else "FAIL"


def log_counts(logdir):
    """Per spectra file: spectra processed; plus catalog-level counts. Order-independent."""
    files, cat = {}, set()
    for f in glob.glob(os.path.join(logdir, "mock_run_*.log")):
        for line in open(f, errors="replace"):
            m = re.search(r"Completed processing of (\d+) spectra from \S*/(spectra-16-\d+\.fits)", line)
            if m:
                files[m.group(2)] = int(m.group(1))
            m = re.search(r"(objects in catalog: \d+|restricting to [^:]+: \d+ objects remain)", line)
            if m:
                cat.add(m.group(1))
    return files, sorted(cat)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run")
    ap.add_argument("--ref")
    ap.add_argument("--kit-root", default=os.path.realpath(os.path.join(os.path.dirname(__file__), "..")))
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    p = pins(a.kit_root)
    ref = a.ref or p["GATE_A_REFERENCE"]
    if a.self_test:
        run, out = ref, a.out or "-"
    else:
        if not a.run:
            sys.exit("--run is required")
        run = os.path.realpath(a.run)
        out = a.out or os.path.join(run, "provenance", "gate_a")
    R = Report()
    print(f"Gate A  run={run}\n        ref={ref}  {'(SELF-TEST: data checks only)' if a.self_test else ''}")

    # A0 reference integrity
    sums = os.path.join(ref, "SHA256SUMS")
    ok_pin = sha256(sums) == p["GATE_A_REFERENCE_SUMS_SHA256"]
    ok_files = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=ref).returncode == 0
    R.add("A0 reference integrity", True, ok_pin and ok_files, f"SHA256SUMS pin {'ok' if ok_pin else 'MISMATCH'}; files {'ok' if ok_files else 'FAIL'}")

    rs, ns = kv(os.path.join(ref, "provenance/STAGED.env")), kv(os.path.join(run, "provenance/STAGED.env"))
    if not a.self_test:
        # A1 identity and topology
        ok = (ns.get("SCIENCE_CODE_SHA") == p["SCIENCE_SHA"] and ns.get("KIT_COMMIT", "DRAFT") != "DRAFT"
              and ns.get("WRAPPER_SHA256") == rs.get("WRAPPER_SHA256") == p["WRAPPER_SHA256"]
              and ns.get("LAUNCHER_SHA256") == rs.get("LAUNCHER_SHA256") == p["LAUNCHER_SHA256"]
              and ns.get("TOPOLOGY", "").startswith("start=174,end=176,window=2,"))
        R.add("A1 identity + topology", True, ok,
              f"science {ns.get('SCIENCE_CODE_SHA', '?')[:12]} kit {ns.get('KIT_COMMIT', '?')[:12]} "
              f"wrapper {ns.get('WRAPPER_SHA256', '?')[:8]} launcher {ns.get('LAUNCHER_SHA256', '?')[:8]} {ns.get('TOPOLOGY')}")
        # A2 resolved settings vs the reference BASELINE.env
        rb, nb = kv(os.path.join(ref, "outputs/BASELINE.env")), kv(os.path.join(run, "outputs/BASELINE.env"))
        diffs = []
        for k in sorted(set(rb) | set(nb)):
            if k in BASELINE_SKIP:
                continue
            x, y = rb.get(k), nb.get(k)
            if k in BASELINE_REALPATH and x and y:
                x, y = os.path.realpath(x), os.path.realpath(y)
            if x != y:
                diffs.append(f"{k}: ref={rb.get(k)} run={nb.get(k)}")
        R.add("A2 resolved settings = reference BASELINE.env", True, not diffs and len(nb) > 0, "; ".join(diffs) or f"{len(rb) - len(BASELINE_SKIP)} keys equal")
        # A3 Slurm state
        ids = open(os.path.join(run, "provenance/FINDER_JOB_IDS.txt")).read().split()
        rows = []
        for j in ids:
            q = subprocess.run(["sacct", "-j", j, "-X", "-n", "-P", "--format=State,ExitCode,NodeList"],
                               capture_output=True, text=True).stdout.strip().split("|")
            rows.append((j, q))
        ok = len(ids) == 1 and all(q[:2] == ["COMPLETED", "0:0"] for _, q in rows)
        R.add("A3 Slurm COMPLETED 0:0", True, ok, "; ".join(f"{j} {'/'.join(q)}" for j, q in rows))

    # A4-A7 processed h5
    rdir, ndir = os.path.join(ref, "outputs/figures/processed"), os.path.join(run, "outputs/figures/processed")
    rset, nset = sorted(os.listdir(rdir)), sorted(os.listdir(ndir))
    R.add("A4 h5 file set", True, rset == nset == H5_FILES, f"ref={rset} run={nset}")
    det_ok, schema_ok, det_detail, info = True, True, [], []
    for name in H5_FILES:
        if name not in nset:
            continue
        with h5py.File(os.path.join(rdir, name), "r") as fr, h5py.File(os.path.join(ndir, name), "r") as fn:
            sch_r = {k: (fr[k].shape, str(fr[k].dtype)) for k in fr}
            sch_n = {k: (fn[k].shape, str(fn[k].dtype)) for k in fn}
            attrs_eq = {k: str(v) for k, v in fr.attrs.items()} == {k: str(v) for k, v in fn.attrs.items()}
            schema_ok &= sch_r == sch_n and attrs_eq
            if sch_r != sch_n or not attrs_eq:
                det_detail.append(f"{name}: schema/attrs differ")
                continue
            for k in DET_FULL:
                eq = bitwise_rows(fr[k][()], fn[k][()])
                det_ok &= bool(eq.all())
                det_detail.append(f"{name}:{k} {eq.sum()}/{eq.size}")
            for k, sl in DET_ONE_DLA.items():
                eq = bitwise_rows(fr[k][sl], fn[k][sl])
                det_ok &= bool(eq.all())
                det_detail.append(f"{name}:{k}[one-DLA] {eq.sum()}/{eq.size}")
            for k in RECORD_ONLY_H5:
                eq = bitwise_rows(fr[k][()], fn[k][()])
                info.append(f"{name}:{k} {eq.sum()}/{eq.size}")
    R.add("A5 h5 schema + attrs", True, schema_ok, "datasets, shapes, dtypes, attrs equal" if schema_ok else "; ".join(d for d in det_detail if "schema" in d))
    bad = [d for d in det_detail if not re.search(r" (\d+)/\1$", d)]
    R.add("A6 h5 deterministic fields bitwise", True, det_ok and schema_ok,
          f"{len(det_detail) - len(bad)}/{len(det_detail)} field checks exact" + (": " + "; ".join(bad) if bad else ""))
    R.add("A7 h5 stochastic fields (record only)", False, True, "; ".join(info))

    # A8-A9 slice catalogs
    cat_ok, cat_detail, cat_info = True, [], []
    for name in CAT_FILES:
        fr_, fn_ = os.path.join(ref, "outputs", name), os.path.join(run, "outputs", name)
        if not os.path.exists(fn_):
            cat_ok = False
            cat_detail.append(f"{name} missing")
            continue
        tr, tn = fitsio.read(fr_, ext="DLACAT"), fitsio.read(fn_, ext="DLACAT")
        if tr.dtype != tn.dtype:
            cat_ok = False
            cat_detail.append(f"{name}: schema differs")
            continue
        _, ir = np.unique(tr["TARGETID"], return_index=True)
        _, inn = np.unique(tn["TARGETID"], return_index=True)
        rt, nt = tr[ir], tn[inn]
        shared, ia, ib = np.intersect1d(rt["TARGETID"], nt["TARGETID"], return_indices=True)
        for c in CAT_DET:
            eq = bitwise_rows(rt[c][ia], nt[c][ib])
            cat_ok &= bool(eq.all())
            cat_detail.append(f"{name}:{c} {eq.sum()}/{eq.size}")
        same_set = np.array_equal(np.unique(tr["TARGETID"]), np.unique(tn["TARGETID"]))
        cnt_r = dict(zip(*np.unique(tr["TARGETID"], return_counts=True)))
        cnt_n = dict(zip(*np.unique(tn["TARGETID"], return_counts=True)))
        same_cnt = sum(cnt_r.get(t) == cnt_n.get(t) for t in shared)
        cat_info.append(f"{name}: TARGETID sets {'equal' if same_set else 'differ'}; rows {len(tr)}/{len(tn)}; "
                        f"absorber counts equal for {same_cnt}/{len(shared)}")
    R.add("A8+A9 catalog schema + deterministic columns bitwise", True, cat_ok, "; ".join(cat_detail))
    R.add("A9b catalog sightline set and absorber counts (record only)", False, True, "; ".join(cat_info))

    # A10 log counts
    rf, rc = log_counts(os.path.join(ref, "outputs/logs"))
    nf, nc = log_counts(os.path.join(run, "outputs/logs"))
    R.add("A10 spectra read/processed counts", True, rf == nf and rc == nc and len(rf) == 2,
          f"ref {rf} {rc}; run {nf} {nc}")

    # A11 runtime evidence (compute node, kit libcerf, no home paths, compiled Voigt)
    if not a.self_test:
        recs = sorted(glob.glob(os.path.join(run, "outputs/logs/runtime_env_*.txt")))
        kit_root = ns.get("KIT_ROOT", "")
        kit_cerf = os.path.realpath(os.path.join(kit_root, "lib/libcerf.so.2.5"))
        problems = []
        if len(recs) != 1:
            problems.append(f"{len(recs)} runtime records (expected 1)")
        for r in recs:
            d = kv(r)
            body = open(r).read()
            mapped = re.search(r"^libcerf_mapped (\S+)$", body, re.M)
            homes = re.search(r"^home_paths (\S+)$", body, re.M)
            checks = {
                "compute node": d.get("SLURMD_NODENAME", "none") != "none" and d.get("HOST", "").startswith("nid"),
                "job id": d.get("SLURM_JOB_ID") in ids,
                "kit identity": d.get("KIT_COMMIT") == ns.get("KIT_COMMIT") and d.get("KIT_INSTALL_SHA256") == ns.get("KIT_INSTALL_SHA256"),
                "installed kit on CFS": kit_root.startswith(p["CAMPAIGN_CFS_ROOT"] + "/launchkits/kit-"),
                "kit libcerf mapped": bool(mapped) and os.path.realpath(mapped.group(1)) == kit_cerf,
                "no home paths": bool(homes) and homes.group(1) == "NONE"
                                 and not any(x.startswith(HOMES) for x in d.get("LD_LIBRARY_PATH", "").split(":")),
                "compiled Voigt": "voigt_owner VoigtProfile" in body and "voigt_fallback_warnings 0" in body,
                "pinned stack": d.get("DESI_ENV", "").endswith(" " + p["DESI_ENV_VERSION"]) and d.get("PYTHONNOUSERSITE") == "1",
                "runtime check": "RUNTIME_CHECK PASS" in body,
            }
            problems += [f"{os.path.basename(r)}: {k}" for k, v in checks.items() if not v]
        R.add("A11 runtime evidence", True, not problems, "; ".join(problems) or f"{os.path.basename(recs[0])}: all 9 conditions met")

    # A12 logs: no Voigt fallback, no hard errors
    logs = glob.glob(os.path.join(run, "outputs/logs/*.log"))
    if not a.self_test:
        logs += glob.glob(os.path.join(run, "code/slurm/nersc/production/logs/*.log"))
    hits = [f for f in logs if FALLBACK in open(f, errors="replace").read()]
    errs = [f for f in logs if HARD_ERRORS.search(open(f, errors="replace").read())]
    R.add("A12 no Voigt fallback, no hard errors", True, not hits and not errs and logs,
          f"{len(logs)} logs; fallback in {len(hits)}; hard errors in {len(errs)}")

    verdict = R.verdict()
    print(f"\nGATE A VERDICT: {verdict}" + ("  (self-test: not a Gate-A result)" if a.self_test else ""))
    doc = {"verdict": verdict, "self_test": a.self_test, "run": run, "reference": ref,
           "kit_commit": ns.get("KIT_COMMIT"), "kit_install_sha256": ns.get("KIT_INSTALL_SHA256"),
           "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checks": R.checks}
    if out != "-":
        if os.path.exists(out):
            sys.exit(f"refusing to overwrite {out}")
        os.makedirs(out)
        json.dump(doc, open(os.path.join(out, "GATE_A_REPORT.json"), "x"), indent=1)
        with open(os.path.join(out, "GATE_A_REPORT.md"), "x") as fh:
            fh.write(f"# Gate A: {verdict}\n\nrun `{run}`\nreference `{ref}`\nkit `{doc['kit_commit']}`\n\n")
            fh.write("| check | gated | result | detail |\n|---|---|---|---|\n")
            for c in R.checks:
                fh.write(f"| {c['id']} | {'yes' if c['gated'] else 'record'} | {'PASS' if c['pass'] else 'FAIL'} | {c['detail']} |\n")
    sys.exit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()
