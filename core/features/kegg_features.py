"""The KEGG feature basis — what an organism looks like to the model.

An organism is a binary vector over **KEGG orthologs (KOs)** called on its mOTU representative
genome. KOs rather than raw gene clusters: interpretable, denser, and they make function-ablation
experiments native, because a KEGG module IS a set of feature columns. The rest of the pipeline
(samples, pools, splits, hard-negative mining, dataset layout) does not care which feature basis
is used.

Two routes to KO content (both inputs already local):
  ROUTE 1 (direct, simplest — implemented here):
      data/raw/mOTUsv4.representatives.kegg   genome_id \t K00088;K00134;...   (124,295 reps)
      data/raw/mOTUsv4.0.gtdb.taxonomy.rep.tsv  MOTU \t GENOME \t taxonomy     (mOTU → representative)
      → mOTU → KO set directly. No NR30 catalogue needed.
  ROUTE 2 (cluster-aggregated, finer; optional cross-check):
      data/processed/cluster_annotations.pkl.gz  (query=cluster_id; KEGG_ko, KEGG_Module, …)
      + the NR30 cluster catalogue → KO = union of carried clusters' KOs.

KO grouping for the coarser / interpretable bases:
      data/raw/kegg_pathway_map.json   {"ko_to_path": {K00001: [map00010, …]}}
      data/raw/kegg_hierarchy.json     {map01100: {Super: Metabolism, Class: …}}

⚠️ VERIFY FIRST (id reconciliation): the dataset's gut mOTU ids are 'mOTUv4.1_xxxxxx' (DATASET_SPEC),
the rep table is mOTUsv4.0 ('mOTUv4.0_xxxxxx') and the .kegg keys are genome ids
('ACIN21-1_..._MAG_...'). Confirm the v4.0↔v4.1 mapping and the GENOME↔.kegg-key match before trusting
the matrix. This is the first task in DATA_PREP.md.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np

REPR_KEGG = Path("data/raw/mOTUsv4.representatives.kegg")
MOTU_REP  = Path("data/raw/mOTUsv4.0.gtdb.taxonomy.rep.tsv")
#: Anchored on THIS FILE, not on the working directory. A bare relative path meant
#: gene_encoder="pathway" only built when CWD happened to be the repo root; resolving
#: it through Paths() fixed that but introduced a worse failure, because Paths() also
#: walks up from CWD — so the module raised at IMPORT time from anywhere outside the
#: repo. The file's own location is the one thing that does not depend on the caller.
KO_PATH   = Path(__file__).resolve().parents[2] / "data/raw/kegg_pathway_map.json"
KO_HIER   = Path("data/raw/kegg_hierarchy.json")

HIGH_PREVALENCE_CUT = 0.99          # drop near-ubiquitous KOs (uninformative)
TARGET_DIMS = {"1K": 1000, "5K": 5000, "10K": 10000, "20K": 20000}   # or None = use all informative KOs


def load_motu_to_rep(path: Path = MOTU_REP) -> dict[str, str]:
    """mOTU id → representative genome id (from the GTDB rep table)."""
    out = {}
    with open(path) as f:
        next(f)                                     # header: MOTU \t GENOME \t GTDBR220
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                out[p[0]] = p[1]
    return out


def load_representative_kos(path: Path = REPR_KEGG, keep_genomes: set[str] | None = None) -> dict[str, set[str]]:
    """genome id → set of KOs (streams the 722MB .kegg; pass keep_genomes to keep only what you need)."""
    out = {}
    with open(path) as f:
        for line in f:
            gid, _, kos = line.rstrip("\n").partition("\t")
            if keep_genomes is not None and gid not in keep_genomes:
                continue
            out[gid] = set(k for k in kos.split(";") if k)
    return out


def motu_ko_sets(gut_motu_ids: list[str], *, motu_to_rep=None, rep_kos=None) -> dict[str, set[str]]:
    """mOTU id → KO set, for the requested mOTUs (chains mOTU → rep genome → KOs)."""
    motu_to_rep = motu_to_rep or load_motu_to_rep()
    wanted_reps = {motu_to_rep[m] for m in gut_motu_ids if m in motu_to_rep}
    rep_kos = rep_kos or load_representative_kos(keep_genomes=wanted_reps)
    return {m: rep_kos.get(motu_to_rep.get(m, ""), set()) for m in gut_motu_ids}


def build_ko_schema(motu_kos: dict[str, set[str]], vocab_motu_ids: list[str], *,
                    high_prev_cut: float = HIGH_PREVALENCE_CUT, target_dims=TARGET_DIMS) -> dict[str, list[str]]:
    """KO vocabulary by prevalence over the VOCAB pool — the NEGATIVE / non-gut pool, so that
    the feature columns are selected WITHOUT looking at the gut targets, which would be
    circular. Pass the non-gut mOTU ids as vocab_motu_ids. Count KO prevalence, drop
    near-ubiquitous, sort by prevalence desc, truncate per variant.
    If target_dims is None, returns {'KEGG': <all informative KOs>}."""
    n = max(len(vocab_motu_ids), 1)
    counts: dict[str, int] = {}
    for m in vocab_motu_ids:
        for ko in motu_kos.get(m, ()):
            counts[ko] = counts.get(ko, 0) + 1
    prevalence = {ko: c / n for ko, c in counts.items()}
    survivors = sorted((ko for ko, p in prevalence.items() if p < high_prev_cut),
                       key=lambda k: prevalence[k], reverse=True)
    if target_dims is None:
        return {"KEGG": survivors}   # KEGG ~few thousand KOs → 'all informative' is viable
    return {v: survivors[:t] for v, t in target_dims.items()}


def extract_ko_features(motu_kos: dict[str, set[str]], ko_vocab: list[str], motu_order: list[str]) -> np.ndarray:
    """Binary [n_motus, len(ko_vocab)] presence matrix (rows = motu_order, cols = ko_vocab)."""
    col = {ko: j for j, ko in enumerate(ko_vocab)}
    M = np.zeros((len(motu_order), len(ko_vocab)), dtype=np.float32)
    for i, m in enumerate(motu_order):
        for ko in motu_kos.get(m, ()):
            j = col.get(ko)
            if j is not None:
                M[i, j] = 1.0
    return M


# ── KO → pathway / hierarchy grouping (coarser bases + interpretable function-ablation) ──
def load_ko_to_pathway(path: Path = KO_PATH) -> dict[str, list[str]]:
    return json.loads(Path(path).read_text()).get("ko_to_path", {})


def pathway_columns(ko_vocab: list[str], *, ko_to_path=None) -> dict[str, list[int]]:
    """{pathway map id -> KO-column indices} — the function-ablation grouping.
    Ablate a pathway = zero its columns."""
    ko_to_path = ko_to_path or load_ko_to_pathway()
    col = {ko: j for j, ko in enumerate(ko_vocab)}
    groups: dict[str, list[int]] = {}
    for ko, j in col.items():
        for path_id in ko_to_path.get(ko, ()):
            groups.setdefault(path_id, []).append(j)
    return groups


def pathway_groups_for(ko_vocab: list[str], *, ko_to_path=None,
                       min_size: int = 2) -> list[list[int]]:
    """Pathway groups for ``gene_encoder='pathway'``, as column indices.

    Deterministic: pathways in sorted id order, columns sorted inside each. The model
    concatenates one slice per group, so the ORDER IS PART OF THE ARCHITECTURE and a
    reordering would silently misalign every saved weight. That is also why the groups
    are stored in the checkpoint rather than rebuilt from KEGG at load time.

    ``min_size`` drops one-KO pathways (159 of 465 have fewer than five KOs, 32 have
    exactly one). A group of one is a scaled copy of a single column, which the flat
    projection already provides; keeping it would add a parameter and no structure.
    KOs that end up in no group are not lost: whatever the model is not given here it
    puts in the flat bucket.
    """
    groups = pathway_columns(ko_vocab, ko_to_path=ko_to_path)
    return [sorted(cols) for _, cols in sorted(groups.items()) if len(cols) >= min_size]


if __name__ == "__main__":
    # smoke: prevalence schema over a handful of gut mOTUs (needs the data inputs present)
    import sys
    ids = sys.argv[1:] or []
    if ids:
        mk = motu_ko_sets(ids)
        sch = build_ko_schema(mk, ids, target_dims=None)
        print("KOs in schema:", len(sch["KEGG"]), "| example:", sch["KEGG"][:5])
