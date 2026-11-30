# AlphaGenome 1 on reserved chromosomes

We used the human AlphaGenome 1 ALL_FOLDS checkpoint, SDK 2.0.0 v1 interface, forward strand, 1,048,576-base input, and full-window L2_DIFF_LOG1P scorer from the paper's [acquisition workflow](../README.md#alphagenome-acquisition).
The per-variant score is the maximum across 4,430 tracks in seven assay families.
We fixed this protocol before scoring the test release.

## Reserved-test result

All 9,490 released test variants had finite scores across all 4,430 tracks. The eight prespecified classes covered 9,480 variants, including 948 positives. Their unweighted macro-AUPRC was **37.80%**, with a matched-group bootstrap SE of **2.04 percentage points** (1,000 draws, seed 0). The remaining ten mature-miRNA variants were scored and excluded from the macro by design.

The [plotting CSV](../../../plot_data/heldout_comparators.csv) includes each class and the macro-average. The [test artifact manifest](test.json) records SHA-256 hashes, byte counts and storage locations for the per-track scores, track metadata and request configuration. The [comparator manifest](../comparators.json) pins the cross-client check receipt used by the offline analysis.

## Development discrepancy

The May 2026 archive differed from a fresh run on the first eight pinned development variants at 35,337 of 35,440 track values (relative tolerance 1e-4, absolute tolerance 1e-6).
The largest absolute difference was 0.12204; the rank correlation of the eight maximum scores was 0.9286.
Repeating the live requests reproduced all 35,440 values exactly.
Running the original May code today with its locked 0.6.1 client and default checkpoint also reproduced every fresh score exactly.
This isolates the discrepancy to a difference between the archived results and present-day scoring. Its historical cause remains unknown.
The paper uses fresh AlphaGenome 1 scores only. The May archive and diagnostics remain available for provenance.
[Original scorer](https://github.com/Open-Athena/marin-dna/blob/017b37238a4a67c60f28ff8de869b9e931a8308f/src/bolinas/pipelines/evals/alphagenome.py) · [Diagnostic hashes and comparison](development-check.json)

## Reproduce acquisition

The independently generated eight-variant reference is recorded as `archival-client-today.parquet` in the diagnostic manifest.
To regenerate it, use the pinned source and release from the paper repository root. Set `DATA` to an absolute directory holding the released train and test Parquets.

```bash
curl -fLsS https://raw.githubusercontent.com/Open-Athena/marin-dna/017b37238a4a67c60f28ff8de869b9e931a8308f/src/bolinas/pipelines/evals/alphagenome.py -o "$DATA/historical.py"
uv run --project experiments --locked --with alphagenome==0.6.1 --with polars python - "$DATA" <<'PY'
import sys
from pathlib import Path
import pandas as pd
d = Path(sys.argv[1])
sys.path.insert(0, str(d))
from historical import score_variants_alphagenome
keys = pd.read_parquet(d / "train.parquet", columns=["chrom","pos","ref","alt"]).head(8)
scores = score_variants_alphagenome(keys, num_workers=2)
pd.concat([keys, scores], axis=1).to_parquet(d / "archival-client-today.parquet", index=False)
PY
uv run --project experiments --locked --with alphagenome==2.0.0 python -m experiments.mendelian_heldout.alphagenome parity \
  --release "$DATA/train.parquet" --reference "$DATA/archival-client-today.parquet" --work "$DATA/fresh-check" --workers 4
uv run --project experiments --locked --with alphagenome==2.0.0 python -m experiments.mendelian_heldout.alphagenome test \
  --release "$DATA/test.parquet" --parity "$DATA/fresh-check/parity.json" --work "$DATA/ag-test" --workers 4
```
