---

## Provenance note — reading `BASELINE.env` correctly

This catalogue was produced from a **frozen finder release**: a `git archive`
snapshot of `desi_gpy_dla_detection` at the exact commit used for the previous
2LPT production. A `git archive` tree contains no `.git` directory, so the
launcher's automatic Git discovery cannot see a commit. `BASELINE.env` therefore
records the launcher's *observation*:

```
CODE_COMMIT=unknown
CODE_BRANCH=unknown
CODE_DIRTY=dirty
```

**Neither line is evidence that the science code is unknown or was modified.**
`CODE_DIRTY=dirty` is an artifact of the same failed Git call, not a detected
change. Read the three provenance layers as follows:

| Layer | Field | Meaning |
|---|---|---|
| Launcher observation | `BASELINE.env` `CODE_COMMIT` | what Git could see from a gitless snapshot — expected to be `unknown` |
| Authoritative identity | `STAGED.env` / pre-run manifest | the frozen source SHA, recorded before launch and verified blob-by-blob |
| Released value | FITS `CODECMT` | the authoritative SHA, explicitly supplied at packaging |

**The FITS header `CODECMT` is the authoritative code identity for this catalogue.**
`BASELINE.env` remains the authoritative record of the *resolved science
configuration* (model, grids, cuts, sampling counts) — every field except the
three `CODE_*` lines.

The frozen finder release, including the exact source, model, sampling grids,
prior catalogues and compiled Voigt extension, is published at:

```
/global/cfs/cdirs/desicollab/users/jibancat/DLA/finder_mirror/gp_dla_2lpt1_891db99/
```

### Reproducibility caveat

The multi-DLA SIR resampling step is **unseeded**. Re-running this exact
configuration on the same input yields statistically equivalent but **not
byte-identical** absorber catalogues. Provenance here guarantees identity of
method and configuration, not bitwise reproduction of stochastic output.

### Launch kit (finder-2lpt-v1 campaign)

This run was staged and submitted by the `finder-2lpt-v1` launch kit. The kit adds no science:
it verifies the mirror above, stages it, and supplies the runtime (pinned `main-2.3.1` stack and a
byte-identical `libcerf.so.2.5`). Its identity — commit, install checksum, and the qualified tag
`finder/2lpt-v1-kit.1` once Gate A has passed — is in `provenance/STAGED.env`, and the per-job
runtime records are in `provenance/finder_logs/runtime_env_*.txt` of the durable copy.
