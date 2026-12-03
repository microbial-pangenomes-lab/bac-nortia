"""Readable SHAP labels: panfeed hashes traced to gene presence or named variants, VCF ANN labels."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bac_nortia.config import NortiaConfig
from bac_nortia.interpretation.feature_labels import (
    check_label_inputs, parse_ann, resolve_labels, short_protein, vcf_labels,
)
from bac_nortia.interpretation.panfeed_trace import (
    _alleles, _union_call, kmer_window, name_variants, revcomp, trace_panfeed, usable_id,
)

FLANK = 400
INS42 = "GCAGCTGAAACCGGTAAAGCGCTGGAAAGCGATTCTCAGGCT"  # 14 sense codons
N = 80
GROUPS = {
    "T83I": range(0, 30),      # gyrA ACC>ATC, also K250R (linked, far away)
    "weak": range(0, 10),      # gyrA A150V, but its hash claims samples 0-19
    "up15": range(20, 45),     # gyrA c.-15G>A
    "ins": [*range(10, 20), *range(40, 45)],  # 4 bp insertion at c.-100 (shifts genome coordinates)
    "del200": range(50, 60),   # gyrA 6 bp in-frame deletion at codon 200 (wild-type k-mer)
    "syn": range(60, 70),      # gyrA L120L CTG>CTA
    "D87N": range(70, 80),     # gyrA GAC>AAT, two SNPs in one codon
    "ins42": range(60, 66),    # gyrA 42 bp in-frame insertion after codon 280
    "Q12*": range(30, 50),     # nfxB CAG>TAG
    "fs45": range(60, 75),     # nfxB 1 bp deletion in L45 (wild-type k-mer)
    "start": range(5, 12),     # nfxB ATG>ATA
    "qnr": range(40, 80),      # qnrS1 presence
}


def _cds(rng, n_codons):
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT"
             if a + b + c not in ("TAA", "TAG", "TGA")]
    return "ATG" + "".join(rng.choice(sense) for _ in range(n_codons - 2)) + "TAA"


def _kmer(seq, centre):
    return seq[centre - 15:centre + 16]


def _put(seq, index, codon):
    return seq[:index * 3] + codon + seq[index * 3 + 3:]


@pytest.fixture(scope="module")
def pangenome(tmp_path_factory):
    """80 genomes (S00-S79) plus a wild-type reference REF1, as GFFs with ##FASTA."""
    d = tmp_path_factory.mktemp("pangenome")
    rng = random.Random(1)
    gyrA = _cds(rng, 300)
    for index, codon in ((82, "ACC"), (86, "GAC"), (119, "CTG"), (149, "GCA"), (249, "AAA")):
        gyrA = _put(gyrA, index, codon)
    nfxB = _put(_cds(rng, 120), 11, "CAG")
    nfxB = nfxB[:43 * 3] + "GCACTG" + nfxB[45 * 3:]  # A44 L45: the deletion cannot left-shift
    qnr = _cds(rng, 200)
    rand = lambda n: "".join(rng.choice("ACGT") for _ in range(n))  # noqa: E731
    left, mid, right, qnr_flank = rand(FLANK), rand(FLANK), rand(FLANK), rand(300)
    left = left[:FLANK - 15] + "G" + left[FLANK - 14:]

    names = [f"S{i:02d}" for i in range(N)] + ["REF1"]
    coding, contigs_of = {}, {}
    for i, name in enumerate(names):
        has = (lambda g: name != "REF1" and i in GROUPS[g])  # noqa: E731
        g = gyrA
        if has("T83I"):
            g = _put(_put(g, 82, "ATC"), 249, "AGA")
        if has("weak"):
            g = _put(g, 149, "GTA")
        if has("syn"):
            g = _put(g, 119, "CTA")
        if has("D87N"):
            g = _put(g, 86, "AAT")
        if has("ins42"):
            g = g[:280 * 3] + INS42 + g[280 * 3:]
        if has("del200"):
            g = g[:199 * 3] + g[199 * 3 + 6:]
        lf = left
        if has("up15"):
            lf = lf[:FLANK - 15] + "A" + lf[FLANK - 14:]
        if has("ins"):
            lf = lf[:FLANK - 100] + "TTTT" + lf[FLANK - 100:]
        b = nfxB
        if has("start"):
            b = b[:2] + "A" + b[3:]
        if has("Q12*"):
            b = b[:33] + "T" + b[34:]
        if has("fs45"):
            b = b[:44 * 3] + b[44 * 3 + 1:]
        coding[name] = {"gyrA": g, "nfxB": b}
        contig1 = lf + g + mid + revcomp(b) + right
        gs, bs = len(lf) + 1, len(lf) + len(g) + len(mid) + 1
        feats = [("contig_1", gs, gs + len(g) - 1, "+", f"{name}_gyrA"),
                 ("contig_1", bs, bs + len(b) - 1, "-", f"{name}_nfxB")]
        contigs = {"contig_1": contig1}
        if has("qnr"):
            contigs["contig_2"] = qnr_flank + qnr + qnr_flank
            feats.append(("contig_2", 301, 300 + len(qnr), "+", f"{name}_qnr"))
        contigs_of[name] = contigs
        with open(d / f"{name}.gff", "w") as out:
            out.write("##gff-version 3\n")
            for contig, s, e, strand, fid in feats:
                out.write(f"{contig}\tsynthetic\tCDS\t{s}\t{e}\t.\t{strand}\t0\tID={fid};locus_tag={fid}\n")
            out.write("##FASTA\n")
            for contig, seq in contigs.items():
                out.write(f">{contig}\n{seq}\n")
    (d / "gffs.txt").write_text("".join(f"{d / n}.gff\n" for n in names))

    def cells(tag):
        row = []
        for i, name in enumerate(names):
            if tag == "qnr" and not (i in GROUPS["qnr"] and name != "REF1"):
                row.append("")
            elif tag == "rfx":
                row.append(f"{name}_rfx" if i < 3 else f"{name}_refound_1")
            elif tag == "gyrA" and name == "S01":
                row.append("S01_gyrA_pseudo")
            else:
                row.append(f"{name}_{tag}")
        return row

    with open(d / "gpa.csv", "w") as out:
        out.write(",".join(["Gene", "Non-unique Gene name", "Annotation", *names]) + "\n")
        for cluster, non_unique, annotation, tag in (
                ("gyrA", "", "hypothetical protein;DNA gyrase subunit A;GyrA", "gyrA"),
                ("group_7", "nfxB", "\"regulator, NfxB\"", "nfxB"),
                ("qnrS1", "", "quinolone resistance", "qnr"),
                ("group_9", "rfx", "refound gene", "rfx")):
            out.write(",".join([cluster, non_unique, annotation, *cells(tag)]) + "\n")

    s00, s79 = coding["S00"]["gyrA"], coding["S79"]["gyrA"]
    everyone = set(range(N))
    group = {k: set(v) for k, v in GROUPS.items()}
    hashes = {  # hash: ([(cluster, k-mer)], carriers or None for a member without a pattern)
        "h_T83I": ([("gyrA", _kmer(s00, 247)), ("gyrA", _kmer(s00, 249))], group["T83I"]),
        "h_T83I_wt": ([("gyrA", _kmer(coding["S45"]["gyrA"], 247))], everyone - group["T83I"]),
        "h_linked": ([("gyrA", _kmer(s00, 247)), ("gyrA", _kmer(s00, 249)),
                      ("gyrA", _kmer(s00, 748))], group["T83I"]),
        "h_choice": ([("gyrA", _kmer(s00, 247))] + [("qnrS1", qnr[i:i + 31]) for i in (10, 60, 110)],
                     group["T83I"]),
        "h_weak": ([("gyrA", _kmer(s00, 448))], set(range(20))),
        "h_up15": ([("gyrA", _kmer(contigs_of["S25"]["contig_1"], FLANK - 15))], group["up15"]),
        "h_del200": ([("gyrA", _kmer(s79, 600))], everyone - group["del200"]),
        "h_syn": ([("gyrA", _kmer(coding["S60"]["gyrA"], 359))], group["syn"]),
        "h_D87N": ([("gyrA", _kmer(coding["S70"]["gyrA"], 259))], group["D87N"]),
        # k-mer wholly inside the insertion: no base maps to the reference
        "h_ins42": ([("gyrA", INS42[5:36])], group["ins42"]),
        # wild-type k-mer over codons 83-87: lost through T83I (30 of 50) or D87N (10 of 50)
        "h_qrdr_wt": ([("gyrA", _kmer(coding["S45"]["gyrA"], 253))],
                      everyone - group["T83I"] - group["D87N"] - group["syn"]),
        "h_Q12": ([("group_7", _kmer(coding["S35"]["nfxB"], 34))], group["Q12*"]),
        "h_fs45": ([("group_7", revcomp(_kmer(coding["S79"]["nfxB"], 132)))], everyone - group["fs45"]),
        "h_start": ([("group_7", coding["S06"]["nfxB"][:31])], group["start"]),
        "h_qnr": ([("qnrS1", qnr[50:81])], group["qnr"]),
        "h_qnr_member": ([("qnrS1", "")], None),
        "h_rfx": ([("group_9", "ACGTACGTACGTACGTACGTACGTACGTACG")], set(range(40))),
        "h_multi": ([(f"c{i}", rand(31)) for i in range(6)], set(range(10))),
    }
    with open(d / "kmers_to_hashes.tsv", "w") as out:
        out.write("cluster\tk-mer\thashed_pattern\n")
        for h, (rows, _) in hashes.items():
            for cluster, kmer in rows:
                out.write(f"{cluster}\t{kmer}\t{h}\n")
    samples = names[:-1]
    patterns = {h: np.array([i in carriers for i in range(N)], dtype=np.uint8)
                for h, (_, carriers) in hashes.items() if carriers is not None}
    return {"dir": d, "samples": samples, "patterns": patterns, "hashes": list(hashes)}


@pytest.fixture(scope="module")
def traced(pangenome):
    pytest.importorskip("Bio")
    d = pangenome["dir"]
    return trace_panfeed(
        pangenome["hashes"], pangenome["patterns"], pangenome["samples"],
        d / "kmers_to_hashes.tsv", d / "gpa.csv", gff_list=d / "gffs.txt",
        reference_strains=["PAO1", "REF1"], n_jobs=1, seed=0)


def test_parallel_matches_serial(pangenome, traced, monkeypatch):
    """Chunked scans and the process pool give the serial result (n_jobs -1 = all cores)."""
    import bac_nortia.interpretation.panfeed_trace as pt
    d = pangenome["dir"]
    kmers = pt.read_kmers(d / "kmers_to_hashes.tsv", set(pangenome["hashes"]))
    meta, cells = pt.read_panaroo_csv(d / "gpa.csv", {"gyrA", "group_7"}, {"gyrA", "qnrS1"})
    first = pt.read_kmers(d / "kmers_to_hashes.tsv", set(pangenome["hashes"]), max_store=1)
    monkeypatch.setattr(pt, "SCAN_CHUNK", 64)
    assert pt.read_kmers(d / "kmers_to_hashes.tsv", set(pangenome["hashes"]), n_jobs=4) == kmers
    assert pt.read_kmers(d / "kmers_to_hashes.tsv", set(pangenome["hashes"]), max_store=1,
                         n_jobs=4) == first
    assert pt.read_panaroo_csv(d / "gpa.csv", {"gyrA", "group_7"}, {"gyrA", "qnrS1"},
                               n_jobs=-1) == (meta, cells)
    parallel = trace_panfeed(
        pangenome["hashes"], pangenome["patterns"], pangenome["samples"],
        d / "kmers_to_hashes.tsv", d / "gpa.csv", gff_list=d / "gffs.txt",
        reference_strains=["PAO1", "REF1"], n_jobs=4, seed=0)
    frame = lambda r: pd.DataFrame.from_dict(r, orient="index").sort_index().sort_index(axis=1)
    pd.testing.assert_frame_equal(frame(parallel), frame(traced))


@pytest.mark.parametrize("h, variant, consequence, orientation", [
    ("h_T83I", "T83I", "missense", "kmer_is_variant"),
    ("h_T83I_wt", "T83I", "missense", "kmer_is_reference"),   # wild-type k-mer: REF stays the reference
    ("h_linked", "T83I", "missense", "kmer_is_variant"),      # far linked K250R is another block
    ("h_choice", "T83I", "missense", "kmer_is_variant"),      # gyrA beats qnrS1's larger k-mer count
    ("h_up15", "c.-15G>A", "upstream", "kmer_is_variant"),
    ("h_syn", "c.360G>A", "synonymous", "kmer_is_variant"),
    ("h_D87N", "D87N", "missense", "kmer_is_variant"),        # two SNPs, one codon
    ("h_Q12", "Q12*", "nonsense", "kmer_is_variant"),
    ("h_fs45", "L45fs", "frameshift", "kmer_is_reference"),
    ("h_start", "start-lost(M1I)", "start_lost", "kmer_is_variant"),
])
def test_named_variants(traced, h, variant, consequence, orientation):
    rec = traced[h]
    assert (rec["type"], rec["variant"], rec["consequence"], rec["orientation"]) == \
        ("allele", variant, consequence, orientation)
    assert rec["reference"] == "REF1"
    assert rec["support"] >= 0.7


def test_labels_and_gene_names(traced):
    assert traced["h_T83I"]["label"] == "gyrA T83I"
    assert traced["h_T83I"]["gene_source"] == "cluster_id"
    assert traced["h_Q12"]["label"] == "nfxB Q12*"
    assert (traced["h_Q12"]["gene_source"], traced["h_Q12"]["cluster"]) == ("non_unique_name", "group_7")


def test_inframe_deletion_with_wild_type_kmer(traced):
    rec = traced["h_del200"]
    assert rec["consequence"] == "inframe_indel"
    assert rec["orientation"] == "kmer_is_reference"
    assert rec["variant"].startswith("c.") and rec["variant"].endswith("del")


def test_wild_type_kmer_lost_through_several_alleles(traced):
    """No single allele reaches 0.7 (T83I 0.6); T83I or D87N covers 0.8 of the non-carriers."""
    rec = traced["h_qrdr_wt"]
    assert (rec["type"], rec["label"], rec["orientation"]) == ("allele", "gyrA T83I/D87N", "kmer_is_reference")
    assert rec["support"] == pytest.approx(0.8)
    assert (rec["freq_plus"], rec["freq_minus"]) == (0.0, pytest.approx(0.8))
    assert "2 alleles" in rec["note"]


def test_kmer_inside_insertion(traced):
    rec = traced["h_ins42"]
    assert (rec["type"], rec["consequence"], rec["orientation"]) == ("allele", "inframe_indel", "kmer_is_variant")
    assert rec["variant"].startswith("c.") and rec["variant"].endswith("ins42bp")
    assert rec["support"] == pytest.approx(1.0)


def test_union_call_shows_three_alleles():
    ref = "ATG" + "GCT" * 8 + "TAA"
    alleles = [((3 * k + 1, "C", "T"),) for k in range(1, 6)]  # A2V .. A6V
    minus = [{alleles[i % 5]} for i in range(20)]
    plus = [set() for _ in range(20)]
    rec = _union_call(plus, minus, 0.7, ref, 0, len(ref))
    assert rec["variant"] == "A2V/A3V/A4V+1"
    assert rec["support"] == pytest.approx(0.8)
    assert _union_call(plus, minus[:5] + [set()] * 15, 0.7, ref, 0, len(ref)) is None


def test_alleles_merge_snps_in_one_codon():
    variants = {(10, "G", "A"), (11, "A", "T"), (14, "C", "T"), (2, "-", "AA")}
    assert _alleles(variants, 4, 30) == {((10, "G", "A"), (11, "A", "T")), ((14, "C", "T"),),
                                          ((2, "-", "AA"),)}


def test_upstream_insertion_does_not_shift_coordinates(traced):
    """Samples 10-19 carry T83I and a 4 bp upstream insertion; positions stay in reference coordinates."""
    assert traced["h_T83I"]["variant"] == "T83I"
    assert traced["h_T83I"]["window"].startswith("c.2")


def test_presence(traced):
    assert (traced["h_qnr"]["type"], traced["h_qnr"]["label"]) == ("presence", "qnrS1 presence")
    assert traced["h_qnr"]["phi"] == pytest.approx(1.0)
    # a member without a pattern: the empty k-mer row is the gene pattern
    assert traced["h_qnr_member"]["label"] == "qnrS1 presence"


def test_fallbacks(traced):
    assert traced["h_weak"]["label"] == "gyrA k-mer"
    assert "support" in traced["h_weak"]["note"]
    assert traced["h_rfx"]["label"] == "rfx k-mer"
    assert "too few" in traced["h_rfx"]["note"]
    assert (traced["h_multi"]["type"], traced["h_multi"]["label"]) == ("non_specific", "h_multi")


def test_gene_level_without_gff_list(pangenome):
    d = pangenome["dir"]
    out = trace_panfeed(["h_T83I", "h_qnr"], pangenome["patterns"], pangenome["samples"],
                        d / "kmers_to_hashes.tsv", d / "gpa.csv")
    assert out["h_T83I"]["label"] == "gyrA k-mer"
    assert out["h_qnr"]["label"] == "qnrS1 presence"


def test_unmapped_hash_keeps_its_id(pangenome):
    d = pangenome["dir"]
    h = "vYIVSyD9baWB2ZbwU0FJHQ=="
    out = trace_panfeed([h, "some_gene"], {}, pangenome["samples"], d / "kmers_to_hashes.tsv", d / "gpa.csv")
    assert out == {h: {"label": h, "type": "unmapped", "note": "hash not in kmers_to_hashes"}}


@pytest.mark.parametrize("variants, want", [
    ([(14, "C", "T")], ("T2I", "missense")),
    ([(13, "A", "C"), (14, "C", "T")], ("T2L", "missense")),
    ([(15, "C", "T")], ("c.6C>T", "synonymous")),
    ([(16, "C", "T")], ("Q3*", "nonsense")),
    ([(16, "C", "-")], ("Q3fs", "frameshift")),
    ([(17, "-", "T")], ("Q3fs", "frameshift")),
    ([(16, "CAG", "-")], ("c.7_9del", "inframe_indel")),
    ([(16, "-", "AAG")], ("c.6_7insAAG", "inframe_indel")),
    ([(12, "G", "A")], ("start-lost(M1I)", "start_lost")),
    ([(12, "GAC", "-")], ("start-lost(del3bp)", "start_lost")),
    ([(10, "A", "G")], ("c.1A>G", "synonymous")),
    ([(5, "C", "T")], ("c.-5C>T", "upstream")),
    ([(23, "G", "A")], ("c.*2G>A", "downstream")),
    ([(15, "C", "T"), (16, "C", "T")], ("Q3*", "nonsense")),
])
def test_name_variants(variants, want):
    ref = "C" * 10 + "ATGACCCAGTAA" + "G" * 5  # 10 bp upstream, M1 T2 Q3 *4, 5 bp downstream
    assert name_variants(variants, ref, 10, 12)[:2] == want


def test_kmer_window_keeps_the_densest_block():
    assert kmer_window([(100, 130), (102, 132), (500, 530)]) == (102 - 3, 130 + 3)
    # spans without a common position: the block's union
    assert kmer_window([(0, 30), (20, 50), (40, 70)]) == (-3, 73)


def test_usable_id():
    assert usable_id("ABC_00012_pseudo") == "ABC_00012"
    assert usable_id("ABC_00012_len") == "ABC_00012"
    assert usable_id("0_refound_3") is None
    assert usable_id("A_1;A_2") is None
    assert usable_id("") is None


def _config(**kw):
    return NortiaConfig(**{"variant_inputs": [("panfeed", "p.tsv")], "n_jobs": 1, **kw})


def test_resolve_without_inputs_keeps_ids():
    table = resolve_labels(["a", "b"], {}, [], NortiaConfig(variant_inputs=[("rtab", "x")]))
    assert table["label"].tolist() == ["a", "b"]


def test_resolve_dedupes_labels(pangenome, traced):
    d = pangenome["dir"]
    config = _config(panfeed_kmers=str(d / "kmers_to_hashes.tsv"), panaroo_csv=str(d / "gpa.csv"),
                     gff_list=str(d / "gffs.txt"), reference_strains=["REF1"])
    table = resolve_labels(["h_T83I", "h_choice", "h_qnr"], pangenome["patterns"],
                           pangenome["samples"], config)
    assert table["label"].tolist() == ["gyrA T83I", "gyrA T83I [h_choice]", "qnrS1 presence"]


def test_label_inputs_need_panfeed(tmp_path):
    path = tmp_path / "k.tsv"
    path.write_text("")
    with pytest.raises(ValueError, match="panfeed input"):
        check_label_inputs(NortiaConfig(variant_inputs=[("rtab", "x")], panfeed_kmers=str(path),
                                        panaroo_csv=str(path)))
    with pytest.raises(ValueError, match="together"):
        check_label_inputs(_config(panfeed_kmers=str(path)))
    with pytest.raises(FileNotFoundError):
        check_label_inputs(_config(panfeed_kmers=str(path), panaroo_csv=str(tmp_path / "missing.csv")))
    check_label_inputs(_config())


def test_short_protein_and_ann():
    assert short_protein("p.Ser83Leu") == "S83L"
    assert short_protein("p.Gln12*") == "Q12*"
    assert short_protein("p.Leu45fs") == "L45fs"
    entry = "T|missense_variant|MODERATE|gyrA|g1|transcript|t1|protein_coding|1/1|c.248C>T|p.Ser83Leu|"
    assert parse_ann([entry], "T") == ("gyrA", "S83L", "missense_variant")
    assert parse_ann([entry], "G") is None


def test_vcf_labels_from_ann(data_dir):
    name = "NC_011750_232302_C_T"
    out = vcf_labels([name, "not_a_variant"], [str(data_dir / "common.vcf.gz")])
    # synonymous: named in c. notation
    assert out[name]["label"] == "ECIAI39_RS01015 c.51G>A"
    assert list(out) == [name]


def test_pipeline_writes_labels(pangenome, tmp_path):
    pytest.importorskip("Bio")
    pytest.importorskip("shap")
    from bac_nortia.pipeline import NortiaPipeline

    d, samples = pangenome["dir"], pangenome["samples"]
    patterns = pd.DataFrame(pangenome["patterns"], index=samples).T
    patterns.index.name = "hashed_pattern"
    patterns.to_csv(tmp_path / "hashes_to_patterns.tsv", sep="\t")
    resistant = set(GROUPS["T83I"]) | set(GROUPS["Q12*"]) | set(GROUPS["fs45"])
    pd.DataFrame({"sample": samples, "phenotype": [int(i in resistant) for i in range(N)]}) \
        .to_csv(tmp_path / "pheno.tsv", sep="\t", index=False)
    config = NortiaConfig(
        phenotype_path=str(tmp_path / "pheno.tsv"), phenotype_column="phenotype",
        variant_inputs=[("panfeed", str(tmp_path / "hashes_to_patterns.tsv"))],
        model="xgboost", n_optuna_trials=1, cv_folds=2, random_seed=1, use_gpu=False, n_jobs=2,
        output_dir=str(tmp_path / "out"), panfeed_kmers=str(d / "kmers_to_hashes.tsv"),
        panaroo_csv=str(d / "gpa.csv"), gff_list=str(d / "gffs.txt"), reference_strains=["REF1"])
    NortiaPipeline(config).run()
    out = Path(config.output_dir)
    importance = pd.read_csv(out / "shap_importance.tsv", sep="\t")
    assert not (out / "feature_labels.tsv").exists()
    assert {"label", "group", "type", "variant", "orientation", "support", "note"} <= set(importance.columns)
    top = importance.head(config.label_top_n)
    assert top["type"].notna().all() and top["group"].notna().all()
    assert {"gyrA T83I", "nfxB Q12*", "qnrS1 presence"} <= set(importance["label"])
    assert not (out / "shap_summary.png").exists()  # only the aggregated plot

    summary = pd.read_csv(out / "shap_importance_aggregated.tsv", sep="\t")
    assert (out / "shap_summary_aggregated.png").exists()
    assert not (out / "shap_importance_aggregated_features.tsv").exists()
    assert summary["group"].is_unique and summary["rank"].tolist() == list(range(1, len(summary) + 1))
    # every labelled feature is in exactly one group, and the two tables agree
    sizes = top.groupby("group")["feature"].count()
    assert summary.set_index("group")["n_features"].to_dict() == sizes.to_dict()
    members = {f for fs in summary["features"] for f in fs.split(",")}
    assert members == set(top["feature"])
    assert "gyrA T83I" in set(summary["group"])
    # panaroo Annotation; labels keep the gene name or cluster id
    annotation = summary.set_index("group")["annotation"]
    assert annotation["gyrA T83I"] == "DNA gyrase subunit A"
    assert annotation["nfxB Q12*"] == "regulator, NfxB"
    assert (importance.loc[importance["label"] == "qnrS1 presence", "annotation"]
            == "quinolone resistance").all()

def _label_table(rows):
    from bac_nortia.interpretation.feature_labels import LABEL_COLUMNS
    return pd.DataFrame([dict(zip(("feature", "label", "type", "gene", "variant", "orientation"), r))
                         for r in rows], columns=LABEL_COLUMNS)


def test_aggregation_groups():
    from bac_nortia.interpretation.feature_labels import aggregation_groups
    table = _label_table([
        ("a", "gyrA T83I", "allele", "gyrA", "T83I", "kmer_is_variant"),
        ("b", "gyrA T83I [b]", "allele", "gyrA", "T83I", "kmer_is_reference"),
        ("c", "gyrA k-mer", "kmer", "gyrA", None, None),
        ("d", "gyrA k-mer [d]", "kmer", "gyrA", None, None),
        ("e", "qnrS1 presence", "presence", "qnrS1", None, None),
        ("f", "c1_10_A_G", "", None, None, None),
        ("g", "ECIAI39_RS01015 c.51G>A", "vcf", "ECIAI39_RS01015", "c.51G>A", None),
        ("h", "h", "non_specific", None, None, None),
        ("i", "ttgR k-mer", "kmer", "ttgR", None, None),
    ])
    assert aggregation_groups(table) == {
        "a": ("gyrA T83I", False), "b": ("gyrA T83I", True),
        "c": ("gyrA k-mers", False), "d": ("gyrA k-mers", False),
        "e": ("qnrS1 presence", False), "f": ("c1_10_A_G", False),
        "g": ("ECIAI39_RS01015 c.51G>A", False), "h": ("h", False),
        "i": ("ttgR k-mer", False)}  # one feature: singular


def test_aggregate_shap_sums_per_group():
    from bac_nortia.interpretation.shap_analysis import aggregate_shap
    shap_values = np.array([[0.5, -0.2, 0.1, 0.0], [-0.5, 0.4, 0.0, 0.3]])
    X = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])
    names = ["a", "b", "c", "x"]
    groups = {"a": ("gyrA T83I", False), "b": ("gyrA T83I", True), "c": ("gyrA k-mers", False)}
    values, colour, shown, table = aggregate_shap(shap_values, X, names, groups)
    assert shown == ["gyrA T83I (n=2)", "gyrA k-mers"]
    np.testing.assert_allclose(values[:, 0], [0.3, -0.1])
    np.testing.assert_allclose(colour[:, 0], [1, 0])  # top member a (not flipped)
    assert table["feature"].tolist() == ["a", "b", "c"]  # x has no group
    assert table["group_rank"].tolist() == [1, 1, 2]
    assert table["group_mean_abs_shap"].tolist() == pytest.approx([0.2, 0.2, 0.05])
    assert table["colour"].tolist() == [True, False, True]


def test_aggregate_colour_flips_wild_type_top_member():
    from bac_nortia.interpretation.shap_analysis import aggregate_shap
    _, colour, _, table = aggregate_shap(np.array([[0.1, 0.9], [0.2, -0.8]]), np.array([[1, 1], [0, 0]]),
                                         ["a", "b"], {"a": ("g V", False), "b": ("g V", True)})
    np.testing.assert_allclose(colour[:, 0], [0, 1])
    assert table.loc[table["colour"], "feature"].item() == "b"
