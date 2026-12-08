"""Readable labels for SHAP features: panfeed hashes and VCF variants become `<gene> <variant>`."""

from __future__ import annotations

import logging
import os
import re
from collections import Counter

import pandas as pd

from bac_nortia.interpretation.panfeed_trace import HASH_RE, trace_panfeed

logger = logging.getLogger(__name__)

LABEL_COLUMNS = ["feature", "label", "type", "gene", "gene_source", "cluster", "annotation", "phi",
                 "variant", "consequence", "variant_detail", "orientation", "support",
                 "freq_plus", "freq_minus", "n_plus", "n_minus", "window", "reference", "note"]
PANFEED_KEYS = ("panfeed_kmers", "panaroo_csv", "gff_list", "reference_strains")

_AA3 = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
        "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
        "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V", "Ter": "*"}
_AA3_RE = re.compile("|".join(_AA3))


def check_label_inputs(config) -> None:
    """Fail early on inconsistent label inputs."""
    given = [k for k in PANFEED_KEYS if getattr(config, k, None)]
    if not given:
        return
    if not any(vtype == "panfeed" for vtype, _ in config.variant_inputs):
        raise ValueError(f"{', '.join(given)} need a panfeed input (--variant panfeed:PATH)")
    if not (config.panfeed_kmers and config.panaroo_csv):
        raise ValueError("panfeed_kmers and panaroo_csv must be given together")
    for key in ("panfeed_kmers", "panaroo_csv", "gff_list"):
        path = getattr(config, key)
        if path and not os.path.exists(path):
            raise FileNotFoundError(f"{key}: {path} not found")


def wants_labels(config) -> bool:
    return bool(config.panfeed_kmers) or any(vtype == "vcf" for vtype, _ in config.variant_inputs)


def resolve_labels(features, patterns, samples, config, seed=0) -> pd.DataFrame:
    """One row per feature (LABEL_COLUMNS); unresolved features keep their id as label.

    patterns maps a feature to its 0/1 vector over samples and enables the full
    panfeed traceback; other panfeed features get gene-level labels.
    """
    features = list(dict.fromkeys(features))
    records = {f: {"feature": f, "label": f, "type": ""} for f in features}
    if config.panfeed_kmers and config.panaroo_csv:
        traced = trace_panfeed(
            features, patterns, samples, config.panfeed_kmers, config.panaroo_csv,
            gff_list=config.gff_list, reference_strains=config.reference_strains or (),
            max_genes=config.label_max_genes, phi_gene=config.label_phi_gene,
            sample_cap=config.label_sample_cap, min_support=config.label_min_support,
            n_jobs=config.n_jobs, seed=seed)
        for f, rec in traced.items():
            records[f].update(rec)
    vcfs = [path for vtype, path in config.variant_inputs if vtype == "vcf"]
    if vcfs:
        todo = [f for f in features if not records[f]["type"]]
        for f, rec in vcf_labels(todo, vcfs).items():
            records[f].update(rec)
    _dedupe(features, records)
    return pd.DataFrame([records[f] for f in features], columns=LABEL_COLUMNS)


_VCF_NAME = re.compile(r"^.+_\d+_[ACGTNacgtn]+_[ACGTNacgtn*]+$")


def warn_unlabelled(table: pd.DataFrame) -> None:
    """Warn when under half of the labellable features got a label."""
    candidate = (table["type"].fillna("") != "") | table["feature"].map(
        lambda f: bool(HASH_RE.match(f) or _VCF_NAME.match(f)))
    rows = table[candidate]
    failed = rows[rows["label"] == rows["feature"]]
    if rows.empty or len(failed) * 2 <= len(rows):
        return
    reasons = Counter(
        note if isinstance(note, str) and note else (kind or "no annotation found")
        for note, kind in zip(failed["note"], failed["type"].fillna("")))
    logger.warning(
        "Only %d of %d features could be annotated (%s). Check that sample names and ids match "
        "between the variant inputs and --panfeed-kmers / --panaroo-csv / --gff-list, or the "
        "snpEff ANN field for VCFs", len(rows) - len(failed), len(rows),
        ", ".join(f"{n} {reason}" for reason, n in reasons.most_common()))


def aggregation_groups(table: pd.DataFrame) -> dict[str, tuple[str, bool]]:
    """feature -> (group label, flip) for summing SHAP values.

    Features naming the same variant form one group (`gyrA T83I`); the gene's other
    features (no variant: `<gene> k-mer`, `<gene> presence`) form one group per gene,
    `<gene> k-mers` (`<gene> k-mer` when it has one feature).
    flip marks wild-type k-mers, whose value is 1 when the variant is absent.
    Anything else is its own group.
    """
    keys = {}
    for row in table.itertuples(index=False):
        gene = row.gene if isinstance(row.gene, str) and row.gene else None
        variant = row.variant if isinstance(row.variant, str) and row.variant else None
        if gene and variant and row.type in ("allele", "vcf"):
            keys[row.feature] = (f"{gene} {variant}", row.orientation == "kmer_is_reference")
        elif gene and row.type in ("kmer", "presence"):
            keys[row.feature] = ((gene, row.type), False)
        else:
            keys[row.feature] = (row.label, False)
    # gene groups: `<gene> presence` when every member is presence, else `<gene> k-mer(s)`
    kinds, size = {}, Counter()
    for key, _ in keys.values():
        if isinstance(key, tuple):
            kinds.setdefault(key[0], set()).add(key[1])
            size[key[0]] += 1
    out = {}
    for f, (key, flip) in keys.items():
        if isinstance(key, tuple):
            gene = key[0]
            if kinds[gene] == {"presence"}:
                key = f"{gene} presence"
            else:
                key = f"{gene} k-mers" if size[gene] > 1 else f"{gene} k-mer"
        out[f] = (key, flip)
    return out


def _dedupe(features, records) -> None:
    """Suffix repeated labels with a short id; the best-ranked feature keeps the plain label."""
    seen = set()
    for f in features:
        label = records[f]["label"]
        if label in seen and label != f:
            label = f"{label} [{f[:6] if HASH_RE.match(f) else f}]"
            records[f]["label"] = label
        seen.add(label)


def short_protein(hgvs_p: str) -> str:
    """p.Ser83Leu -> S83L, p.Gln12* -> Q12*, p.Leu45fs -> L45fs."""
    return _AA3_RE.sub(lambda m: _AA3[m.group(0)], hgvs_p.removeprefix("p."))


def parse_ann(entries, alt):
    """(gene, variant, effect) from snpEff ANN entries for one ALT allele, or None."""
    for entry in entries:
        f = entry.split("|")
        if len(f) < 11 or f[0] != alt:
            continue
        gene, effect, hgvs_c, hgvs_p = f[3], f[1], f[9], f[10]
        variant = short_protein(hgvs_p) if hgvs_p and "synonymous" not in effect else ""
        return gene, variant or hgvs_c or effect, effect
    return None


def vcf_labels(features, paths) -> dict[str, dict]:
    """Labels from snpEff ANN for `chrom_pos_ref_alt` features."""
    import pysam

    wanted = {}
    for f in features:
        parts = f.rsplit("_", 3)
        if len(parts) == 4 and parts[1].isdigit():
            wanted[f] = (parts[0], int(parts[1]))
    out = {}
    verbosity = pysam.set_verbosity(0)  # silence the missing-index message
    try:
        for path in paths:
            todo = {f: loc for f, loc in wanted.items() if f not in out}
            if not todo:
                break
            with pysam.VariantFile(path) as vcf:
                if "ANN" not in vcf.header.info:
                    logger.warning("%s has no snpEff ANN annotation; its variants keep their ids", path)
                    continue
                if vcf.index is not None:
                    records = (r for chrom, pos in sorted(set(todo.values()))
                               for r in _fetch(vcf, chrom, pos))
                else:
                    records = iter(vcf)
                for r in records:
                    if not r.alts or len(r.alts) > 1:
                        continue
                    name = f"{r.contig}_{r.pos}_{r.ref}_{r.alts[0]}"
                    if name not in todo or name in out:
                        continue
                    ann = parse_ann(r.info.get("ANN") or (), r.alts[0])
                    if ann:
                        gene, variant, effect = ann
                        out[name] = {"type": "vcf", "gene": gene, "gene_source": "ann",
                                     "variant": variant, "consequence": effect,
                                     "label": f"{gene} {variant}" if gene else variant}
                        if len(out) == len(wanted):
                            break
    finally:
        pysam.set_verbosity(verbosity)
    return out


def _fetch(vcf, chrom, pos):
    try:
        return list(vcf.fetch(chrom, pos - 1, pos))
    except ValueError:
        return []
