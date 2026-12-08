"""Trace panfeed k-mer hashes to gene presence or a named variant (e.g. `gyrA T83I`).

Adapted from microGWAS' shap_variants.py. A hash maps through kmers_to_hashes.tsv to
k-mers in panaroo clusters. Gene carriers with and without the k-mer are aligned to one
reference allele per gene, and the difference inside the k-mer window that separates
the two groups is named in that reference's coordinates.
"""

from __future__ import annotations

import csv
import logging
import multiprocessing as mp
import os
import re
from collections import Counter, defaultdict
from urllib.parse import unquote

import numpy as np

logger = logging.getLogger(__name__)

FLANK_UP = 250
FLANK_DOWN = 100
WINDOW_PAD = 3
MAX_REGION = 10_000
MAX_KMERS_STORE = 500
# smallest byte range per process when scanning the k-mer map and panaroo CSV
SCAN_CHUNK = 16 << 20
MIN_GROUP = 5
# variants within this support of the best join its label (S83L+D87N)
HAPLOTYPE_SLACK = 0.05
# a cluster carried by this share of k-mer carriers is preferred
CONTAINMENT = 0.9

HASH_RE = re.compile(r"^[A-Za-z0-9+/]{22}==$")
START_CODONS = {"ATG", "GTG", "TTG"}
# most severe first; a haplotype takes the most severe of its parts
SEVERITY = ("frameshift", "nonsense", "start_lost", "stop_lost", "inframe_indel",
            "missense", "upstream", "synonymous", "downstream")
COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")
_BASES = "TCAG"
_AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
# translation table 11 (same amino acids as the standard code)
CODONS = {a + b + c: _AA[16 * i + 4 * j + k]
          for i, a in enumerate(_BASES) for j, b in enumerate(_BASES) for k, c in enumerate(_BASES)}
_SUFFIX = re.compile(r"_(pseudo|len)$")


def revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]


def translate_codon(codon: str) -> str:
    return CODONS.get(codon, "X")


# --------------------------------------------------------------------------- inputs

def _workers(n_jobs) -> int:
    return n_jobs if n_jobs and n_jobs > 0 else (os.cpu_count() or 1)


def _scan(path, chunk_fn, args, n_jobs) -> list:
    """chunk_fn(path, start, end, *args) over line-aligned byte ranges after the header,
    in n_jobs processes; results in file order."""
    from bac_nortia.io.rtab_panfeed import _split_on_lines

    with open(path, "rb") as handle:
        handle.readline()
        start = handle.tell()
    size = os.path.getsize(path)
    k = max(1, min(_workers(n_jobs), (size - start) // SCAN_CHUNK))
    cuts = _split_on_lines(path, start, size, k)
    ranges = [(path, a, b, *args) for a, b in zip(cuts, cuts[1:]) if b > a]
    pool = _pool(n_jobs, len(ranges))
    try:
        return pool.starmap(chunk_fn, ranges) if pool else [chunk_fn(*r) for r in ranges]
    finally:
        if pool is not None:
            pool.close()
            pool.join()


def _lines(path, start, end):
    with open(path, "rb") as handle:
        handle.seek(start)
        pos = start
        for line in handle:
            if pos >= end:
                break
            pos += len(line)
            yield line


def _kmers_chunk(path, start, end, wanted_b, max_store):
    out = defaultdict(dict)
    for line in _lines(path, start, end):
        last = line.rfind(b"\t")
        h = line[last + 1:].rstrip(b"\r\n")
        if h not in wanted_b:
            continue
        first = line.find(b"\t")
        cluster = line[:first].decode()
        kmer = line[first + 1:last].decode()
        entry = out[h.decode()].setdefault(cluster, [0, [], False])
        if kmer:
            entry[0] += 1
            if len(entry[1]) < max_store:
                entry[1].append(kmer)
        else:
            entry[2] = True
    return dict(out)


def read_kmers(path, wanted, max_store=MAX_KMERS_STORE, n_jobs=1) -> dict:
    """hash -> cluster -> [n k-mers, k-mers kept, has the empty (gene presence) k-mer]."""
    wanted_b = {w.encode() for w in wanted}
    out = defaultdict(dict)
    for part in _scan(path, _kmers_chunk, (wanted_b, max_store), n_jobs):
        for h, clusters in part.items():
            for cluster, (n, kmers, empty) in clusters.items():
                entry = out[h].setdefault(cluster, [0, [], False])
                entry[0] += n
                entry[1].extend(kmers[:max_store - len(entry[1])])
                entry[2] = entry[2] or empty
    return dict(out)


def _panaroo_chunk(path, start, end, samples, meta_wanted, cells_wanted):
    meta, cells = {}, {}
    for raw in _lines(path, start, end):
        line = raw.decode()
        name = next(csv.reader([line]))[0] if line.startswith('"') else line[:line.find(",")]
        if name not in meta_wanted and name not in cells_wanted:
            continue
        row = next(csv.reader([line]))
        meta[name] = (row[1], row[2])
        if name in cells_wanted:
            cells[name] = {s: c for s, c in zip(samples, row[3:]) if c}
    return meta, cells


def panaroo_samples(path) -> list[str]:
    """Sample columns of a panaroo gene_presence_absence.csv."""
    with open(path, newline="") as handle:
        return next(csv.reader([handle.readline()]))[3:]


def check_panaroo_samples(path, samples, reference_strains=()) -> None:
    """Warn about samples or reference strains missing from panaroo."""
    columns = set(panaroo_samples(path))
    missing = [s for s in samples if s not in columns]
    if len(missing) == len(samples):
        logger.warning(
            "None of the %d training samples are columns of %s (e.g. %s vs %s): k-mers cannot be "
            "matched to gene carriers, so no variants are named. Check that the sample names match",
            len(samples), path, ", ".join(map(str, samples[:3])), ", ".join(sorted(columns)[:3]))
    elif missing:
        logger.warning("%d of %d training samples are not columns of %s (e.g. %s); they count as "
                       "not carrying any gene", len(missing), len(samples), path,
                       ", ".join(map(str, missing[:3])))
    absent = [r for r in reference_strains or () if r not in columns]
    if absent:
        logger.warning("Reference strain(s) not in %s: %s", path, ", ".join(absent))


def read_panaroo_csv(path, meta_wanted, cells_wanted, n_jobs=1):
    """cluster -> (non-unique name, annotation) and cluster -> {sample: cell}.

    Lines are filtered on their first field before csv parsing.
    """
    samples = panaroo_samples(path)
    meta, cells = {}, {}
    for m, c in _scan(path, _panaroo_chunk, (samples, set(meta_wanted), set(cells_wanted)), n_jobs):
        meta.update(m)
        cells.update(c)
    return meta, cells


def gene_name(cluster, meta) -> tuple[str, str]:
    """(name, source): panaroo's non-unique gene name, else the cluster id."""
    for value in meta.get(cluster, ("", ""))[0].split(";"):
        if value.strip():
            return value.strip(), "non_unique_name"
    return cluster, "cluster_id"


def gene_product(cluster, meta) -> str:
    """First product in panaroo's Annotation that is not 'hypothetical protein'."""
    products = [p.strip() for p in meta.get(cluster, ("", ""))[1].split(";") if p.strip()]
    named = [p for p in products if p.lower() != "hypothetical protein"]
    return (named or products or [""])[0]


def usable_id(cell: str) -> str | None:
    """Locus tag of a single-copy, non-refound panaroo cell (suffixes stripped)."""
    if not cell or ";" in cell or "refound" in cell:
        return None
    while _SUFFIX.search(cell):
        cell = _SUFFIX.sub("", cell)
    return cell


def sample_name(path: str) -> str:
    base = os.path.basename(path.strip())
    return base.rsplit(".", 1)[0] if "." in base else base


def read_gff_list(path) -> dict[str, str]:
    out = {}
    with open(path) as handle:
        for line in handle:
            if line.strip():
                out.setdefault(sample_name(line), line.strip())
    return out


# --------------------------------------------------------------------------- genomes

def _feature_id(attributes: str):
    for field in attributes.split(";"):
        if field.startswith("ID="):
            return unquote(field[3:].strip())
    return None


def extract_regions(args):
    """Gene +/- flanks on the gene strand for the wanted IDs of one GFF with ##FASTA.

    Returns (sample, {id: (region, up_len, cds_len)}, problem message).
    """
    sample, gff, ids = args
    ids = set(ids)
    if not gff or not os.path.exists(gff):
        return sample, {}, f"no GFF for {sample}"
    features, seqs = {}, {}
    contigs, name, chunks, in_fasta = set(), None, [], False
    with open(gff) as handle:
        for line in handle:
            if in_fasta:
                if line.startswith(">"):
                    if name is not None:
                        seqs[name] = "".join(chunks).upper()
                    name = line[1:].split()[0] if line[1:].strip() else ""
                    name = name if name in contigs else None
                    chunks = []
                elif name is not None:
                    chunks.append(line.strip())
                continue
            if line.startswith("##FASTA"):
                in_fasta = True
                contigs = {f[0] for f in features.values()}
                continue
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n\r").split("\t")
            if len(parts) < 9:
                continue
            fid = _feature_id(parts[8])
            if fid in ids and fid not in features:
                features[fid] = (parts[0].split()[0], int(parts[3]), int(parts[4]), parts[6])
    if name is not None:
        seqs[name] = "".join(chunks).upper()
    out = {}
    for fid, (contig, start, end, strand) in features.items():
        seq = seqs.get(contig)
        if seq is None:
            continue
        if strand == "-":
            left, right = max(0, start - 1 - FLANK_DOWN), min(len(seq), end + FLANK_UP)
            region, up_len = revcomp(seq[left:right]), right - end
        else:
            left, right = max(0, start - 1 - FLANK_UP), min(len(seq), end + FLANK_DOWN)
            region, up_len = seq[left:right], start - 1 - left
        out[fid] = (region, up_len, end - start + 1)
    missing = len(ids) - len(out)
    if not in_fasta and ids:
        return sample, out, f"{sample}: GFF has no ##FASTA section"
    return sample, out, f"{sample}: {missing} id(s) not found" if missing else ""


# --------------------------------------------------------------------------- alignment

def make_aligner():
    from Bio.Align import PairwiseAligner
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -3
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -2
    # free end gaps: regions are clipped at contig ends
    if "end_insertion_score" in dir(type(aligner)):
        aligner.end_insertion_score = 0
        aligner.end_deletion_score = 0
    else:
        aligner.target_end_gap_score = 0
        aligner.query_end_gap_score = 0
    return aligner


def left_shift(ref, pos, allele):
    """Left-normalise an indel so the same event gets the same key."""
    while pos > 0 and ref[pos - 1] == allele[-1]:
        allele = ref[pos - 1] + allele[:-1]
        pos -= 1
    return pos, allele


def align_to_reference(aligner, ref, seq):
    """(sample -> ref position map, variants, covered ref span).

    Variants are (pos, ref, alt) in reference coordinates: deletions (pos, deleted, '-'),
    insertions (pos, '-', inserted) before ref position pos.
    """
    if seq == ref:
        return np.arange(len(seq)), [], (0, len(ref))
    alignment = aligner.align(ref, seq)[0]
    tblocks, qblocks = alignment.aligned
    s2r = np.full(len(seq), -1, dtype=np.int64)
    variants = []
    ref_a = np.frombuffer(ref.encode(), dtype=np.uint8)
    seq_a = np.frombuffer(seq.encode(), dtype=np.uint8)
    prev = None
    for (ts, te), (qs, qe) in zip(tblocks, qblocks):
        ts, te, qs, qe = int(ts), int(te), int(qs), int(qe)
        if prev is not None:
            pt, pq = prev
            if ts > pt:
                variants.append((*left_shift(ref, pt, ref[pt:ts]), "-"))
            if qs > pq:
                p, a = left_shift(ref, ts, seq[pq:qs])
                variants.append((p, "-", a))
        s2r[qs:qe] = np.arange(ts, te)
        for d in np.nonzero(ref_a[ts:te] != seq_a[qs:qe])[0]:
            variants.append((ts + int(d), ref[ts + d], seq[qs + d]))
        prev = (te, qe)
    span = (int(tblocks[0][0]), int(tblocks[-1][1])) if len(tblocks) else (0, 0)
    return s2r, variants, span


_ALIGNER = None


def _align_job(args):
    global _ALIGNER
    key, ref, region = args
    if _ALIGNER is None:
        _ALIGNER = make_aligner()
    return key, region, align_to_reference(_ALIGNER, ref, region)


# --------------------------------------------------------------------------- naming

def c_position(p, up, cds_len) -> str:
    """HGVS-like coordinate of region position p (0-based)."""
    if p < up:
        return f"-{up - p}"
    if p < up + cds_len:
        return str(p - up + 1)
    return f"*{p - up - cds_len + 1}"


def _short_allele(seq):
    return seq if len(seq) <= 6 else f"{len(seq)}bp"


def name_variants(variants, ref, up, cds_len):
    """(label, consequence, c. detail) of a haplotype on the reference region.

    The CDS spans [up, up + cds_len). SNPs in one codon give one amino-acid change;
    synonymous changes are named in c. notation and dropped from the label when
    something non-synonymous is present.
    """
    cds = ref[up:up + cds_len]

    def cp(p):
        return c_position(p, up, cds_len)

    parts, codons, details = [], defaultdict(list), []
    for pos, a, b in sorted(variants):
        if a != "-" and b != "-":
            snp = f"c.{cp(pos)}{a}>{b}"
            details.append(snp)
            if up <= pos < up + cds_len:
                codons[(pos - up) // 3].append((pos - up, snp, b))
            else:
                parts.append((pos, "upstream" if pos < up else "downstream", snp))
            continue
        if b == "-":
            n, first, last = len(a), pos, pos + len(a) - 1
            detail = f"c.{cp(first)}del" if n == 1 else f"c.{cp(first)}_{cp(last)}del"
        else:
            n, first, last = len(b), pos, pos
            detail = f"c.{cp(pos - 1)}_{cp(pos)}ins{_short_allele(b)}"
        details.append(detail)
        if b == "-" and first < up + 3 and last >= up:
            parts.append((pos, "start_lost", f"start-lost(del{n}bp)"))
        elif (b == "-" and up <= first < up + cds_len) or (a == "-" and up < pos < up + cds_len):
            if n % 3:
                codon = (first - up) // 3
                aa = translate_codon(cds[codon * 3:codon * 3 + 3])
                parts.append((pos, "frameshift", f"{aa}{codon + 1}fs"))
            else:
                parts.append((pos, "inframe_indel", detail))
        elif first < up or (a == "-" and pos <= up):
            parts.append((pos, "upstream", detail))
        else:
            parts.append((pos, "downstream", detail))

    for codon, changes in codons.items():
        ref_codon = cds[codon * 3:codon * 3 + 3]
        snps = "+".join(c for _, c, _ in changes)
        if len(ref_codon) < 3:
            parts.append((up + codon * 3, "downstream", snps))
            continue
        alt = list(ref_codon)
        for offset, _, base in changes:
            alt[offset - codon * 3] = base
        alt_codon = "".join(alt)
        ref_aa, alt_aa = translate_codon(ref_codon), translate_codon(alt_codon)
        number, where = codon + 1, up + codon * 3
        if codon == 0 and ref_codon in START_CODONS:
            if alt_codon in START_CODONS:
                parts.append((where, "synonymous", snps))
            else:
                parts.append((where, "start_lost", f"start-lost(M1{alt_aa})"))
        elif ref_aa == alt_aa:
            parts.append((where, "synonymous", snps))
        elif alt_aa == "*":
            parts.append((where, "nonsense", f"{ref_aa}{number}*"))
        elif ref_aa == "*":
            parts.append((where, "stop_lost", f"*{number}{alt_aa}ext"))
        else:
            parts.append((where, "missense", f"{ref_aa}{number}{alt_aa}"))

    parts.sort()
    shown = [p for p in parts if p[1] != "synonymous"] or parts
    consequence = min((k for _, k, _ in parts), key=SEVERITY.index, default="")
    return "+".join(t for _, _, t in shown), consequence, ";".join(details)


def _overlaps(variant, window):
    pos, a, _ = variant
    if a == "-":
        return pos in window or (pos - 1) in window
    return any(p in window for p in range(pos, pos + len(a)))


def phi_coefficient(a, b) -> float:
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    n11, n10 = int((a & b).sum()), int((a & ~b).sum())
    n01, n00 = int((~a & b).sum()), int((~a & ~b).sum())
    den = np.sqrt(float(n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    return float("nan") if den == 0 else (n11 * n00 - n10 * n01) / den


def kmer_window(spans):
    """Padded window: the block of overlapping k-mer spans holding most k-mers.

    Within the block, the intersection of its spans (the union if that is empty).
    """
    spans = sorted(spans)
    blocks, current = [], [spans[0]]
    for lo, hi in spans[1:]:
        if lo <= max(h for _, h in current) + 1:
            current.append((lo, hi))
        else:
            blocks.append(current)
            current = [(lo, hi)]
    blocks.append(current)
    block = max(blocks, key=len)  # first (most upstream) wins ties
    lo, hi = max(s for s, _ in block), min(e for _, e in block)
    if lo > hi:
        lo, hi = min(s for s, _ in block), max(e for _, e in block)
    return lo - WINDOW_PAD, hi + WINDOW_PAD


# --------------------------------------------------------------------------- tracing

def _pool(n_jobs, n_tasks):
    workers = _workers(n_jobs)
    if workers > 1 and n_tasks > 1 and "fork" in mp.get_all_start_methods():
        return mp.get_context("fork").Pool(workers)
    return None


def trace_panfeed(features, patterns, samples, kmers_path, panaroo_csv, gff_list=None,
                  reference_strains=(), max_genes=5, phi_gene=0.9, sample_cap=150,
                  min_support=0.7, n_jobs=1, seed=0) -> dict[str, dict]:
    """Label records for the panfeed hashes among features.

    patterns maps a hash to its 0/1 vector over samples; hashes without one (dropped
    cluster members) get gene-level labels only. Features that are not hashes and are
    not in the k-mer map are left out of the result.
    """
    check_panaroo_samples(panaroo_csv, list(samples), reference_strains)
    kmers = read_kmers(kmers_path, set(features), n_jobs=n_jobs)
    out, specific = {}, {}
    for h in features:
        clusters = kmers.get(h)
        if not clusters:
            if HASH_RE.match(h):
                out[h] = {"label": h, "type": "unmapped", "note": "hash not in kmers_to_hashes"}
            continue
        if len(clusters) > max_genes:
            shown = ",".join(sorted(clusters)[:5]) + (",..." if len(clusters) > 5 else "")
            out[h] = {"label": h, "type": "non_specific", "cluster": shown,
                      "note": f"k-mers in {len(clusters)} clusters"}
            continue
        specific[h] = clusters
    patterned = [h for h in specific if patterns.get(h) is not None]
    meta, cells = read_panaroo_csv(
        panaroo_csv, {c for cl in specific.values() for c in cl},
        {c for h in patterned for c in specific[h]}, n_jobs=n_jobs)
    gene_rows = {c: np.array([bool(row.get(s)) for s in samples]) for c, row in cells.items()}

    def record(cluster, kind, **extra):
        name, source = gene_name(cluster, meta)
        return {"type": kind, "gene": name, "gene_source": source, "cluster": cluster,
                "annotation": gene_product(cluster, meta), **extra}

    alleles = defaultdict(list)
    for h, clusters in specific.items():
        kp = patterns.get(h)
        if kp is None:
            # members: only the k-mer map is known; the empty k-mer is the gene pattern
            cluster = max(sorted(clusters), key=lambda c: (clusters[c][2], clusters[c][0]))
            kind = "presence" if clusters[cluster][2] else "kmer"
            out[h] = record(cluster, kind, note="gene level only (no pattern)")
            continue
        kp = np.asarray(kp) > 0
        scored = []
        for c in sorted(clusters):
            gp = gene_rows.get(c)
            if gp is None:
                continue
            overlap = int((kp & gp).sum())
            phi = phi_coefficient(kp, gp)
            contained = overlap >= CONTAINMENT * max(1, int(kp.sum()))
            key = (contained, 0.0 if np.isnan(phi) else phi, clusters[c][0])
            scored.append((key, c, phi, overlap, int(gp.sum())))
        if not scored:
            out[h] = {"label": h, "type": "unmapped", "cluster": ",".join(sorted(clusters)),
                      "note": "clusters not in panaroo_csv"}
            continue
        _, c, phi, overlap, n_gene = max(scored, key=lambda s: s[0])
        if not np.isnan(phi) and phi >= phi_gene:
            out[h] = record(c, "presence", phi=phi)
        elif overlap == 0 or overlap == n_gene:
            out[h] = record(c, "kmer", phi=phi, note="k-mer does not split gene carriers")
        elif not gff_list:
            out[h] = record(c, "kmer", phi=phi, note="no gff_list")
        else:
            out[h] = record(c, "kmer", phi=phi)
            alleles[c].append(h)

    if alleles:
        _localise(alleles, out, kmers, patterns, samples, cells, gene_rows, gff_list,
                  list(reference_strains or ()), sample_cap, min_support, n_jobs, seed)

    for h, rec in out.items():
        if rec["type"] == "presence":
            rec["label"] = f"{rec['gene']} presence"
        elif rec["type"] == "allele":
            rec["label"] = f"{rec['gene']} {rec['variant']}"
        elif rec["type"] == "kmer":
            rec["label"] = f"{rec['gene']} k-mer"
    return out


def _localise(alleles, out, kmers, patterns, samples, cells, gene_rows, gff_list,
              references, sample_cap, min_support, n_jobs, seed):
    """Name the variant behind each allele hash, updating out in place."""
    perm = np.random.default_rng(seed).permutation(len(samples))
    tasks, wanted = {}, defaultdict(set)
    for c, hashes in alleles.items():
        row, gp = cells[c], gene_rows[c]
        ids = {s: usable_id(row.get(s, "")) for s in samples}
        carriers = [samples[i] for i in perm if gp[i] and ids[samples[i]]]
        groups = []
        for h in hashes:
            kp = np.asarray(patterns[h]) > 0
            plus = [samples[i] for i in perm if kp[i] and gp[i] and ids[samples[i]]][:sample_cap]
            minus = [samples[i] for i in perm if gp[i] and not kp[i] and ids[samples[i]]][:sample_cap]
            if len(plus) < MIN_GROUP or len(minus) < MIN_GROUP:
                out[h]["note"] = "too few single-copy gene carriers"
                continue
            groups.append((h, plus, minus))
        if not groups:
            continue
        ref = next((r for r in references if usable_id(row.get(r, ""))), None)
        ids.update({ref: usable_id(row[ref])} if ref else {})
        background = carriers[:sample_cap]
        needed = set(background) | {s for _, p, m in groups for s in p + m} | ({ref} if ref else set())
        for s in needed:
            wanted[s].add(ids[s])
        tasks[c] = (groups, background, ref, ids)
    if not tasks:
        return

    paths = read_gff_list(gff_list)
    jobs = [(s, paths.get(s), sorted(i)) for s, i in wanted.items()]
    pool = _pool(n_jobs, len(jobs))
    try:
        logger.info("Reading %d GFFs for %d genes", len(jobs), len(tasks))
        results = pool.imap_unordered(extract_regions, jobs, chunksize=4) if pool else map(extract_regions, jobs)
        regions, problems = {}, []
        for sample, found, message in results:
            regions[sample] = found
            if message:
                problems.append(message)
        if problems:
            logger.warning("%d GFF(s) with missing genes or sequence, e.g. %s", len(problems), problems[0])

        refs, align_jobs = {}, []
        for c, (groups, background, ref, ids) in tasks.items():
            info = regions.get(ref, {}).get(ids.get(ref)) if ref else None
            reference = ref
            if info is None:
                # most common CDS among a random sample of gene carriers
                counts, example = Counter(), {}
                for s in sorted(background):
                    found = regions.get(s, {}).get(ids[s])
                    if found:
                        cds = found[0][found[1]:found[1] + found[2]]
                        counts[cds] += 1
                        example.setdefault(cds, (s, found))
                if not counts:
                    for h, _, _ in groups:
                        out[h]["note"] = "gene sequence not found in GFFs"
                    continue
                s, info = example[counts.most_common(1)[0][0]]
                reference = f"most_common_allele:{s}"
            if len(info[0]) > MAX_REGION:
                for h, _, _ in groups:
                    out[h]["note"] = f"region {len(info[0])} bp > {MAX_REGION}"
                continue
            refs[c] = (info, reference)
            distinct = {regions.get(s, {}).get(ids[s], (None,))[0] for _, p, m in groups for s in p + m}
            align_jobs.extend((c, info[0], r) for r in distinct - {None, info[0]})

        aligned = defaultdict(dict)
        align_jobs.sort(key=lambda j: -len(j[1]) * len(j[2]))
        logger.info("Aligning %d gene regions", len(align_jobs))
        if pool is None and len(align_jobs) > 1:
            pool = _pool(n_jobs, len(align_jobs))
        results = pool.imap_unordered(_align_job, align_jobs, chunksize=1) if pool else map(_align_job, align_jobs)
        for c, region, result in results:
            aligned[c][region] = result
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    for c, ((ref_region, up, cds_len), reference) in refs.items():
        groups, _, _, ids = tasks[c]
        cache = aligned[c]
        cache[ref_region] = (np.arange(len(ref_region)), [], (0, len(ref_region)))
        for h, plus, minus in groups:
            def region_of(s):
                found = regions.get(s, {}).get(ids[s])
                return found[0] if found else None
            plus_r = [r for r in map(region_of, plus) if r is not None]
            minus_r = [r for r in map(region_of, minus) if r is not None]
            out[h].update(_call(kmers[h][c][1], plus_r, minus_r, cache,
                                ref_region, up, cds_len, min_support))
            out[h]["reference"] = reference


def _alleles(variants, up, cds_len) -> set[tuple]:
    """One genome's variants as alleles: SNPs in the same codon form one allele."""
    groups = defaultdict(list)
    for v in variants:
        pos, a, b = v
        in_cds = a != "-" and b != "-" and up <= pos < up + cds_len
        groups[("codon", (pos - up) // 3) if in_cds else ("variant", v)].append(v)
    return {tuple(sorted(g)) for g in groups.values()}


def _union_call(plus_genomes, minus_genomes, min_support, ref, up, cds_len) -> dict | None:
    """Wild-type k-mer lost through several alleles (gyrA T83I/D87G/D87N).

    Alleles are added greedily, most separating first, while the support of "carries
    any of them" (min of the share of non-carriers with one, and of carriers with none)
    rises; the call needs at least two alleles and min_support.
    """
    n_plus, n_minus = len(plus_genomes), len(minus_genomes)
    candidates = set().union(*minus_genomes)
    chosen, support = [], 0.0
    hit_plus, hit_minus = 0, 0
    while support < min_support:
        def score(allele):
            hp = sum(1 for g in plus_genomes if allele in g or any(c in g for c in chosen))
            hm = sum(1 for g in minus_genomes if allele in g or any(c in g for c in chosen))
            return min(hm / n_minus, 1 - hp / n_plus), hm, hp
        ranked = sorted(((score(a), a) for a in candidates - set(chosen)),
                        key=lambda x: (-x[0][0], -x[0][1], x[1]))
        if not ranked or ranked[0][0][0] <= support:
            break
        (support, hit_minus, hit_plus), allele = ranked[0]
        chosen.append(allele)
    if len(chosen) < 2 or support < min_support:
        return None
    named = [name_variants(list(a), ref, up, cds_len) for a in chosen]
    shown = [n[0] for n in named[:3]]
    extra = f"+{len(named) - 3}" if len(named) > 3 else ""
    return {"type": "allele", "variant": "/".join(shown) + extra,
            "consequence": min((n[1] for n in named), key=SEVERITY.index),
            "variant_detail": "/".join(n[2] for n in named),
            "orientation": "kmer_is_reference", "support": support,
            "freq_plus": hit_plus / n_plus, "freq_minus": hit_minus / n_minus,
            "note": f"k-mer lost through any of {len(named)} alleles"}


def _ref_span(s2r, start, end):
    """Reference span of genome bases [start, end).

    A k-mer wholly inside an insertion is anchored on the reference bases around it.
    None when it falls in an end gap.
    """
    mapped = s2r[start:end]
    mapped = mapped[mapped >= 0]
    if len(mapped):
        return int(mapped.min()), int(mapped.max())
    before, after = s2r[:start], s2r[end:]
    before, after = before[before >= 0], after[after >= 0]
    if len(before) and len(after):
        return int(before[-1]), int(after[0])
    return None


def _call(kmer_list, plus, minus, aligned, ref, up, cds_len, min_support) -> dict:
    """Variant separating plus (gene carriers with the k-mer) from minus (without)."""
    spans, found = {}, False
    for region in plus:
        s2r = aligned[region][0]
        for kmer in kmer_list:
            if kmer in spans:
                continue
            for probe in (kmer, revcomp(kmer)):
                start = region.find(probe)
                if start >= 0:
                    found = True
                    span = _ref_span(s2r, start, start + len(probe))
                    if span:
                        spans[kmer] = span
                    break
    if not spans:
        if found:
            return {"note": "k-mer carriers do not align to the reference allele "
                            "(divergent alleles or merged genes in the cluster)"}
        return {"note": "k-mer not found in sampled genomes"}
    lo, hi = kmer_window(spans.values())
    window = set(range(lo, hi + 1))
    lo, hi = max(lo, 0), min(hi + 1, len(ref))

    def calls(regions):
        covered, counts, genomes = 0, Counter(), []
        for region in regions:
            _, variants, span = aligned[region]
            if span[0] > lo or span[1] < hi:
                continue
            covered += 1
            inside = {v for v in variants if _overlaps(v, window)}
            counts.update(inside)
            genomes.append(_alleles(inside, up, cds_len))
        return covered, counts, genomes

    n_plus, plus_counts, plus_genomes = calls(plus)
    n_minus, minus_counts, minus_genomes = calls(minus)
    result = {"n_plus": n_plus, "n_minus": n_minus,
              "window": f"c.{c_position(lo, up, cds_len)}_{c_position(hi - 1, up, cds_len)}"}
    if n_plus < MIN_GROUP or n_minus < MIN_GROUP:
        return {**result, "note": "k-mer window not covered in enough genomes"}

    scored = {}
    for v in sorted(set(plus_counts) | set(minus_counts)):
        fp, fm = plus_counts[v] / n_plus, minus_counts[v] / n_minus
        if fp > fm:
            scored[v] = ("kmer_is_variant", min(fp, 1 - fm), fp, fm)
        elif fm > fp:
            # the k-mer spells the reference allele, lost in the variant carriers
            scored[v] = ("kmer_is_reference", min(fm, 1 - fp), fp, fm)
    if not scored:
        return {**result, "note": "no difference from the reference in the k-mer window"}
    best = max(scored, key=lambda v: (scored[v][1], -v[0]))
    orientation, support, fp, fm = scored[best]
    if support < min_support:
        union = _union_call(plus_genomes, minus_genomes, min_support, ref, up, cds_len)
        if union:
            return {**result, **union}
        label = name_variants([best], ref, up, cds_len)[0]
        return {**result, "support": support, "freq_plus": fp, "freq_minus": fm,
                "note": f"best variant {label} has support {support:.2f} < {min_support}"}
    floor = max(min_support, support - HAPLOTYPE_SLACK)
    haplotype = [v for v, s in scored.items() if s[0] == orientation and s[1] >= floor]
    label, consequence, detail = name_variants(haplotype, ref, up, cds_len)
    return {**result, "type": "allele", "variant": label, "consequence": consequence,
            "variant_detail": detail, "orientation": orientation, "support": support,
            "freq_plus": fp, "freq_minus": fm}
