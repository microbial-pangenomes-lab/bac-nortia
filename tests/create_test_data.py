"""Regenerate tests/data/ from the full dataset (requires bcftools + bgzip)."""
import gzip
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

_CURRENT_DIR = Path(__file__).resolve().parent
_DATA_DIR = _CURRENT_DIR / "data"

if (_DATA_DIR / "data.tsv").exists():
    print(f"[INFO] Found {_DATA_DIR / 'data.tsv'}, generating embeddings.Rtab...")
    _df = pd.read_csv(_DATA_DIR / "data.tsv", sep="\t")
    _samples = _df.iloc[:, 0].tolist()
    
    np.random.seed(42)
    _emb_data = np.random.randn(50, len(_samples)).astype(str)
    
    with open(_DATA_DIR / "embeddings.Rtab", "w") as _f:
        _f.write("Feature\t" + "\t".join(_samples) + "\n")
        for _i in range(50):
            _f.write(f"emb_{_i}\t" + "\t".join(_emb_data[_i]) + "\n")
    print("[SUCCESS] embeddings.Rtab generated successfully.\n")
else:
    raise FileNotFoundError(f"[ERROR] Could not find {_DATA_DIR / 'data.tsv'}. Cannot generate embeddings.")


SRC = Path(__file__).parent.parent.parent / "data"
DST = Path(__file__).parent / "data"
N_SAMPLES, N_GENES, N_UNITIGS, N_VCF, N_PANFEED = 50, 1000, 2000, 500, 3000

if (SRC / "data.tsv").exists():
    DST.mkdir(exist_ok=True)

    # 1. Phenotype TSV — first N_SAMPLES rows
    df = pd.read_csv(SRC / "data.tsv", sep="\t")
    samples = df.iloc[:N_SAMPLES, 0].tolist()
    df.iloc[:N_SAMPLES].to_csv(DST / "data.tsv", sep="\t", index=False)

    # 2. Rtab (gene presence/absence) — first N_GENES rows, subset columns
    rtab = pd.read_csv(SRC / "gene_presence_absence.Rtab", sep="\t", index_col=0)
    cols = [c for c in samples if c in rtab.columns]
    rtab.loc[rtab.index[:N_GENES], cols].to_csv(
        DST / "gene_presence_absence.Rtab", sep="\t"
    )

    # 3. Unitigs gzipped Rtab — first N_UNITIGS rows, subset columns
    with gzip.open(SRC / "unitigs.unique_rows.Rtab.gz", "rt") as f:
        header = f.readline().strip().split("\t")
        si = [i for i, s in enumerate(header[1:]) if s in samples]
        rows = [[header[0]] + [header[1:][i] for i in si]]
        for j, line in enumerate(f):
            if j >= N_UNITIGS:
                break
            p = line.strip().split("\t")
            rows.append([p[0]] + [p[1:][i] for i in si])
    with gzip.open(DST / "unitigs.unique_rows.Rtab.gz", "wt") as f:
        for row in rows:
            f.write("\t".join(row) + "\n")

    # 4 & 5. VCF files via bcftools + bgzip (preserves bgzip format for pysam)
    def subset_vcf(src_name, dst_name, n_variants=None):
        sample_str = ",".join(samples)
        result = subprocess.run(
            ["bcftools", "view", "-s", sample_str, str(SRC / src_name)],
            capture_output=True, text=True, check=True,
        )
        lines = result.stdout.splitlines()
        header = [l for l in lines if l.startswith("#")]
        variants = [l for l in lines if not l.startswith("#")]
        if n_variants:
            variants = variants[:n_variants]
        raw = "\n".join(header + variants) + "\n"
        bgzip = subprocess.run(
            ["bgzip", "-c"], input=raw.encode(), capture_output=True, check=True,
        )
        (DST / dst_name).write_bytes(bgzip.stdout)

    subset_vcf("common.vcf.gz", "common.vcf.gz", n_variants=N_VCF)
    subset_vcf("rare.vcf.gz", "rare.vcf.gz")

    # 6. regions.tsv — copy as-is (already small)
    shutil.copy(SRC / "regions.tsv", DST / "regions.tsv")

    # 7. Panfeed TSV — first N_PANFEED rows, subset columns
    with open(SRC / "hashes_to_patterns.tsv") as f:
        header = f.readline().strip().split("\t")
        si = [i for i, s in enumerate(header[1:]) if s in samples]
        rows = [[header[0]] + [header[1:][i] for i in si]]
        for j, line in enumerate(f):
            if j >= N_PANFEED:
                break
            p = line.strip().split("\t")
            rows.append([p[0]] + [p[1:][i] for i in si])
    with open(DST / "hashes_to_patterns.tsv", "w") as f:
        for row in rows:
            f.write("\t".join(row) + "\n")

    print("Done.")
else:
    raise FileNotFoundError(f"[ERROR] Source raw data not found in {SRC}. Cannot extract the rest of the data.")
