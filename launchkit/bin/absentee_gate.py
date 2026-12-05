#!/usr/bin/env python3
"""launchkit/bin/absentee_gate.py — completeness rule for positions without a processed h5 (kit.2).

PI ruling 3(a), CP5 recovery, 2026-12-05: a position that has no processed h5 is allowed ONLY
when its pixel has zero quasars in the finder's own selection. There is no count limit: every
absent position is tested, and a single absent position whose pixel has a selected quasar fails.

The finder's selection for one pixel (frozen 891db99, read from the staged tree, not re-typed):
  desi-DLAGP.py read_mock_catalog: catalog rows with constants.zmin_qso < Z < constants.zmax_qso
  dlasearch.py dlasearch_mock:     ... whose TARGETID is in the FIBERMAP of spectra-16-<hpx>.fits;
                                   an empty selection returns before any output file is written.
Positions are enumerated with the staged tree's own resume_positions.speclist_positions (the
enumeration that produced the not-done list).

usage:
  absentee_gate.py --code <staged tree> --mockdir <mock dir> --qsocat <quasar catalog> --not-done <file>
  absentee_gate.py --self-test
Prints one ABSENTEE line per absent position, then one ABSENTEE_GATE line. Writes nothing.
Exit status: 0 PASS; 1 FAIL (an absent position has selected quasars); 2 input or usage error.
"""
import argparse
import ast
import os
import sys

import numpy as np


def finder_z_bounds(code):
    """(zmin_qso, zmax_qso) from the staged constants.py, parsed (no import, no side effects)."""
    tree = ast.parse(open(os.path.join(code, "constants.py")).read())
    vals = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("zmin_qso", "zmax_qso") and isinstance(node.value, ast.Constant):
                vals[name] = float(node.value.value)
    if set(vals) != {"zmin_qso", "zmax_qso"}:
        raise ValueError(f"constants.py: zmin_qso/zmax_qso not found as plain numbers ({vals})")
    return vals["zmin_qso"], vals["zmax_qso"]


def selected_count(cat_tid, cat_z, fm_tid, zmin, zmax):
    """Catalog rows the finder would process for a pixel: zmin < Z < zmax and TARGETID in the fibermap."""
    zsel = (cat_z > zmin) & (cat_z < zmax)
    return int(np.isin(cat_tid[zsel], fm_tid).sum())


def read_not_done(path, n_positions):
    out = []
    for raw in open(path):
        s = raw.strip()
        if not s:
            continue
        if not s.isdigit():
            raise ValueError(f"not-done list: not a position index: {s!r}")
        i = int(s)
        if i >= n_positions:
            raise ValueError(f"not-done list: position {i} outside [0, {n_positions})")
        out.append(i)
    if len(set(out)) != len(out):
        raise ValueError("not-done list: repeated position")
    return sorted(out)


def spectra_paths(mockdir):
    """healpix -> spectra file path, with the finder's own folder walk (spectra-16/<l1>/<l2>/spectra-16-<l2>.fits)."""
    datapath = os.path.join(mockdir, "spectra-16")
    paths = {}
    for l1 in os.listdir(datapath):
        p1 = os.path.join(datapath, l1)
        if not os.path.isdir(p1):
            continue
        for l2 in os.listdir(p1):
            f = os.path.join(p1, l2, f"spectra-16-{l2}.fits")
            if os.path.exists(f):
                paths[int(l2)] = f
    return paths


def gate(code, mockdir, qsocat, not_done_file):
    import fitsio
    sys.path.insert(0, os.path.join(code, "slurm", "nersc", "production"))
    import resume_positions  # staged 891db99 copy: the enumeration behind the not-done list
    zmin, zmax = finder_z_bounds(code)
    pos = resume_positions.speclist_positions(mockdir)
    paths = spectra_paths(mockdir)
    if sorted(paths) != [hp for _, hp in pos]:
        raise ValueError("spectra file walk differs from resume_positions.speclist_positions")
    absent = read_not_done(not_done_file, len(pos))
    rows = []
    if absent:
        cat = fitsio.read(qsocat, ext=1, columns=["TARGETID", "Z"])
        for i in absent:
            hp = pos[i][1]
            fm = fitsio.read(paths[hp], ext="FIBERMAP", columns=["TARGETID"])["TARGETID"]
            n_sel = selected_count(cat["TARGETID"], cat["Z"], fm, zmin, zmax)
            n_any = int(np.isin(cat["TARGETID"], fm).sum())
            rows.append((i, hp, len(fm), n_any, n_sel))
    for i, hp, n_fm, n_any, n_sel in rows:
        print(f"ABSENTEE position={i} healpix={hp} fibermap_targets={n_fm} catalog_rows_any_z={n_any} "
              f"selected_{zmin:g}<z<{zmax:g}={n_sel} -> {'explained' if n_sel == 0 else 'NOT EXPLAINED'}")
    bad = [r for r in rows if r[4] != 0]
    verdict = "PASS" if not bad else "FAIL"
    print(f"ABSENTEE_GATE {verdict} positions={len(pos)} absent={len(rows)} explained={len(rows) - len(bad)} "
          f"rule=zero_selected_quasars zmin={zmin:g} zmax={zmax:g} (strict) no_count_limit"
          + ("" if not bad else " not_explained=" + ",".join(f"{r[0]}:{r[1]}:{r[4]}" for r in bad)))
    return 0 if not bad else 1


def self_test():
    """Decision rule on synthetic arrays (no files): what counts as a selected quasar."""
    tid = np.array([10, 11, 12, 13, 14, 15, 15], dtype=np.int64)
    z = np.array([3.0, 1.5, 4.5, 2.0, 4.25, 3.9, 1.0])
    cases = [  # (description, fibermap TARGETIDs, expected count)
        ("a quasar in range in the pixel -> 1 (reject)", [10, 99], 1),
        ("only out-of-range redshifts in the pixel -> 0 (accept)", [11, 12], 0),
        ("z exactly at zmin and zmax: strict bounds -> 0 (accept)", [13, 14], 0),
        ("in-range quasars exist but not in this pixel -> 0 (accept)", [11, 98], 0),
        ("empty fibermap -> 0 (accept)", [], 0),
        ("repeated TARGETID, one row in range -> 1 (reject)", [15], 1),
    ]
    ok = True
    for desc, fm, exp in cases:
        got = selected_count(tid, z, np.array(fm, dtype=np.int64), 2.0, 4.25)
        ok &= got == exp
        print(f"  {'PASS' if got == exp else 'FAIL'}  {desc} (got {got})")
    print(f"SELF_TEST {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code")
    ap.add_argument("--mockdir")
    ap.add_argument("--qsocat")
    ap.add_argument("--not-done")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not (a.code and a.mockdir and a.qsocat and a.not_done):
        ap.error("--code, --mockdir, --qsocat and --not-done are required")
    try:
        return gate(a.code, a.mockdir, a.qsocat, a.not_done)
    except Exception as e:  # any input problem is a refusal, never a pass
        print(f"ABSENTEE_GATE ERROR {type(e).__name__}: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
