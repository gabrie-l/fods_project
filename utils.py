import os
import torch
import zipfile
import pandas as pd
import scanpy as sc
import numpy as np
from gprofiler import GProfiler
from dataclasses import dataclass
from scipy.sparse import issparse


def read_atera(path: str, sample_col: str, sample_name: str) -> sc.AnnData:
    from shapely.geometry import Polygon

    adata = sc.read_10x_h5(os.path.join(path, "cell_feature_matrix.h5"))

    cells_df = pd.read_parquet(os.path.join(path, "cells.parquet"))
    cells_df.set_index("cell_id", inplace=True)

    adata.obs = cells_df.loc[adata.obs_names]
    adata.obsm["spatial"] = adata.obs[["x_centroid", "y_centroid"]].to_numpy()

    adata = adata[:, adata.var["feature_types"] == "Gene Expression"].copy()

    # 2. Cell and nucleus boundary geometries
    cell_bounds_df = pd.read_parquet(
        os.path.join(path, "cell_boundaries.parquet"),
        columns=["cell_id", "vertex_x", "vertex_y"],
    )
    adata.obs["cell_boundaries"] = (
        cell_bounds_df.groupby("cell_id")[["vertex_x", "vertex_y"]]
        .apply(lambda g: Polygon(g.to_numpy()) if len(g) >= 3 else None)
        .reindex(adata.obs_names)
    )

    nuc_bounds_df = pd.read_parquet(
        os.path.join(path, "nucleus_boundaries.parquet"),
        columns=["cell_id", "vertex_x", "vertex_y"],
    )
    adata.obs["nucleus_boundaries"] = (
        nuc_bounds_df.groupby("cell_id")[["vertex_x", "vertex_y"]]
        .apply(lambda g: Polygon(g.to_numpy()) if len(g) >= 3 else None)
        .reindex(adata.obs_names)
    )
    adata.uns["metrics_summary"] = pd.read_csv(
        os.path.join(path, "metrics_summary.csv")
    )
    # store raw counts on layer and do log(cp10k + 1)
    adata.layers["raw_counts"] = adata.X
    sc.pp.normalize_total(adata, target_sum=10000)
    sc.pp.log1p(adata)
    # dummy columns for data processing
    adata.obs[sample_col] = sample_name

    return adata


def map_adata_to_cellphonedb(
    zip_path: str,
    adata,
    gene_col: str = "hgnc_symbol",  # 'hgnc_symbol', 'gene_name', or 'ensembl'
    adata_gene_col: (
        str | None
    ) = None,  # None uses adata.var_names; or specify a column in adata.var
):
    """
    takes in path for cellphonedb.zip file and adata object
    process LR pairs and genes of interest in adata
    """
    # ---------------------------------------------------------
    # Step 1: Load all CSV tables from cellphonedb.zip
    # ---------------------------------------------------------
    cpdb_dfs = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for filename in zf.namelist():
            if filename.endswith(".csv"):
                key = os.path.basename(filename).replace(".csv", "")
                with zf.open(filename) as f:
                    cpdb_dfs[key] = pd.read_csv(f)

    genes = cpdb_dfs["gene_table"]
    proteins = cpdb_dfs["protein_table"]
    complex_comp = cpdb_dfs["complex_composition_table"]
    multidata = cpdb_dfs["multidata_table"]
    interactions = cpdb_dfs["interaction_table"]

    # Extract gene set from adata
    if adata_gene_col is None:
        adata_genes = set(adata.var_names.astype(str))
    else:
        adata_genes = set(adata.var[adata_gene_col].astype(str))

    # ---------------------------------------------------------
    # Step 2: Map Genes -> Proteins -> Multidata (Monomers & Complexes)
    # ---------------------------------------------------------
    # Keep only available gene identifier columns + foreign key to avoid collisions
    keep_gene_cols = [
        c for c in [gene_col, "ensembl", "uniprot", "protein_id"] if c in genes.columns
    ]
    # Keep unique cols (in case gene_col == "ensembl")
    keep_gene_cols = list(dict.fromkeys(keep_gene_cols))

    gene_prot = (
        genes[keep_gene_cols]
        .drop_duplicates()
        .merge(
            proteins[["id_protein", "protein_multidata_id"]].drop_duplicates(),
            left_on="protein_id",
            right_on="id_protein",
            how="inner",
        )
    )
    gene_prot["in_adata"] = gene_prot[gene_col].isin(adata_genes)

    base_cols = [c for c in [gene_col, "ensembl", "uniprot"] if c in gene_prot.columns]
    base_cols = list(dict.fromkeys(base_cols))

    # Path A: Monomeric proteins (protein_multidata_id IS the id_multidata)
    monomers = gene_prot[base_cols + ["protein_multidata_id", "in_adata"]].copy()
    monomers = monomers.rename(columns={"protein_multidata_id": "id_multidata"})
    monomers["is_complex_subunit"] = False
    monomers["total_subunits_required"] = 1

    # Path B: Multi-subunit complexes (protein_multidata_id -> complex_multidata_id)
    complexes = gene_prot.merge(
        complex_comp[
            ["complex_multidata_id", "protein_multidata_id", "total_protein"]
        ].drop_duplicates(),
        on="protein_multidata_id",
        how="inner",
    )
    complexes = complexes[
        base_cols + ["complex_multidata_id", "in_adata", "total_protein"]
    ].copy()
    complexes = complexes.rename(
        columns={
            "complex_multidata_id": "id_multidata",
            "total_protein": "total_subunits_required",
        }
    )
    complexes["is_complex_subunit"] = True

    # Combine both paths and attach multidata metadata
    multidata_cols = [
        c
        for c in ["id_multidata", "name", "receptor", "is_complex"]
        if c in multidata.columns
    ]
    gene_to_multidata = pd.concat([monomers, complexes], ignore_index=True)
    gene_to_multidata = gene_to_multidata.merge(
        multidata[multidata_cols].rename(columns={"name": "partner_name"}),
        on="id_multidata",
        how="inner",
    ).drop_duplicates(subset=[gene_col, "id_multidata"])

    # Check if ALL subunits of a multidata entity are present in adata
    subunit_check = (
        gene_to_multidata.groupby("id_multidata")
        .agg(
            subunits_in_adata=("in_adata", lambda x: int(x.sum())),
            total_mapped_genes=(gene_col, "nunique"),
            all_subunits_in_adata=("in_adata", "all"),
            genes_list=(gene_col, lambda x: sorted(list(set(x.dropna())))),
        )
        .reset_index()
    )

    gene_to_multidata = gene_to_multidata.merge(
        subunit_check[["id_multidata", "all_subunits_in_adata"]],
        on="id_multidata",
        how="left",
    )

    # ---------------------------------------------------------
    # Step 3: Deliverable 1 - Gene-Centric Mapping DataFrame
    # ---------------------------------------------------------
    inter_cols = [
        "id_interaction",
        "id_cp_interaction",
        "multidata_1_id",
        "multidata_2_id",
    ]

    p1 = interactions[inter_cols].merge(
        gene_to_multidata,
        left_on="multidata_1_id",
        right_on="id_multidata",
        how="inner",
    )
    p1["partner_role"] = "Partner_1"

    p2 = interactions[inter_cols].merge(
        gene_to_multidata,
        left_on="multidata_2_id",
        right_on="id_multidata",
        how="inner",
    )
    p2["partner_role"] = "Partner_2"

    gene_lr_df = pd.concat([p1, p2], ignore_index=True)
    gene_lr_df = (
        gene_lr_df[gene_lr_df["in_adata"]]
        .sort_values(["id_interaction", "partner_role", gene_col])
        .reset_index(drop=True)
    )

    # Contiguous 0-indexed numerical ID alongside native id_interaction
    unique_interactions = sorted(interactions["id_interaction"].unique())
    interaction_to_idx = {
        inter_id: idx for idx, inter_id in enumerate(unique_interactions)
    }
    gene_lr_df["interaction_idx"] = gene_lr_df["id_interaction"].map(interaction_to_idx)

    # ---------------------------------------------------------
    # Step 4: Deliverable 2 - Interaction-Centric Summary DataFrame
    # ---------------------------------------------------------
    meta_multidata = (
        multidata[multidata_cols]
        .rename(columns={"name": "partner_name"})
        .merge(subunit_check, on="id_multidata", how="left")
    )

    lr_pairs_df = (
        interactions[inter_cols]
        .merge(
            meta_multidata.add_suffix("_1"),
            left_on="multidata_1_id",
            right_on="id_multidata_1",
            how="left",
        )
        .merge(
            meta_multidata.add_suffix("_2"),
            left_on="multidata_2_id",
            right_on="id_multidata_2",
            how="left",
        )
    )

    lr_pairs_df["both_partners_complete_in_adata"] = lr_pairs_df[
        "all_subunits_in_adata_1"
    ].fillna(False) & lr_pairs_df["all_subunits_in_adata_2"].fillna(False)
    lr_pairs_df["any_gene_in_adata"] = (
        lr_pairs_df["subunits_in_adata_1"].fillna(0) > 0
    ) | (lr_pairs_df["subunits_in_adata_2"].fillna(0) > 0)
    lr_pairs_df["interaction_idx"] = lr_pairs_df["id_interaction"].map(
        interaction_to_idx
    )

    # Order columns cleanly
    desired_gene_cols = base_cols + [
        "id_interaction",
        "interaction_idx",
        "id_cp_interaction",
        "partner_role",
        "id_multidata",
        "partner_name",
        "is_complex",
        "receptor",
        "all_subunits_in_adata",
    ]
    gene_lr_df = gene_lr_df[[c for c in desired_gene_cols if c in gene_lr_df.columns]]

    desired_pair_cols = [
        "id_interaction",
        "interaction_idx",
        "id_cp_interaction",
        "multidata_1_id",
        "partner_name_1",
        "genes_list_1",
        "is_complex_1",
        "receptor_1",
        "all_subunits_in_adata_1",
        "multidata_2_id",
        "partner_name_2",
        "genes_list_2",
        "is_complex_2",
        "receptor_2",
        "all_subunits_in_adata_2",
        "any_gene_in_adata",
        "both_partners_complete_in_adata",
    ]
    lr_pairs_df = lr_pairs_df[
        [c for c in desired_pair_cols if c in lr_pairs_df.columns]
    ]

    return gene_lr_df, lr_pairs_df, cpdb_dfs


def get_gene_orthologues(
    adata: sc.AnnData,
    organism: str = "mmusculus",
    target: str = "hsapiens",
    unmapped: str = "upper",
) -> sc.AnnData:
    """
    converts mouse adata gene names into human orthologues

    gProfiler reports a gene without an orthologue as the string "N/A" (not NaN),
    including well-known genes it fails on (Cd68, Pf4, Notch4, H2-Eb1, Trac, ...).
    `unmapped` decides what happens to those genes:
      "upper":  keep them under the upper-cased mouse symbol (Cd68 -> CD68), so
                they stay in the model and can still match CellPhoneDB (default)
      "drop":   remove them
      "legacy": keep them as "N/A", "N/A-1", ... (pre-fix behaviour), needed only
                to line up with artifacts trained before the fix; see
                is_legacy_gene_list
    """
    if unmapped not in {"upper", "drop", "legacy"}:
        raise ValueError(f"Unknown unmapped mode: {unmapped!r}")

    gp = GProfiler(return_dataframe=True)

    orth = gp.orth(
        organism="mmusculus",
        target="hsapiens",
        query=adata.var_names.tolist(),
    )

    # Mouse gene -> human gene
    has_name = orth["name"].notna()
    if unmapped != "legacy":
        has_name &= ~orth["name"].astype(str).isin(["N/A", "None", ""])
    mapping = (
        orth.loc[has_name]
        .drop_duplicates("incoming")
        .set_index("incoming")["name"]
        .to_dict()
    )

    # Original mouse gene names
    mouse_genes = adata.var_names.tolist()
    if unmapped == "upper":
        for gene in mouse_genes:
            mapping.setdefault(gene, gene.upper())

    # Keep only mouse genes with a (possibly fallback) human name
    keep = [gene in mapping for gene in mouse_genes]

    # Filter adata
    adata = adata[:, keep].copy()

    # Replace mouse names with human orthologues
    adata.var_names = [mapping[gene] for gene in adata.var_names]

    # Make names unique
    adata.var_names_make_unique()
    return adata


def is_legacy_gene_list(genes) -> bool:
    """True if a saved gene list contains gProfiler "N/A" names (pre-fix artifact)."""
    return any(str(g) == "N/A" or str(g).startswith("N/A-") for g in genes)


@dataclass
class LRCatalog:
    """Holds the contiguous 0..L-1 LR mapping and gene index lookups into adata."""

    df: pd.DataFrame  # Shape (L, ...), indexed 0..L-1 by lr_idx
    n_lr_pairs: int  # L
    idx_to_name: dict[int, str]  # lr_idx -> e.g. "CXCL12_CXCR4"
    name_to_idx: dict[str, int]  # "CXCL12_CXCR4" -> lr_idx
    idx_to_cpdb_id: dict[int, str]  # lr_idx -> id_cp_interaction
    sender_gene_indices: list[
        np.ndarray
    ]  # Length L; each entry is 1D array of adata var indices
    receiver_gene_indices: list[np.ndarray]


def build_lr_catalog(
    active_lr_pairs: pd.DataFrame,
    adata,
    orient_by_receptor: bool = True,
) -> LRCatalog:
    """
    Creates a contiguous 0..L-1 mapping from filtered CellPhoneDB pairs
    and resolves gene names to integer column indices in adata.
    """
    df = active_lr_pairs.copy().reset_index(drop=True)
    var_index = pd.Index(adata.var_names.astype(str))

    sender_names, receiver_names = [], []
    sender_genes_col, receiver_genes_col = [], []
    sender_indices, receiver_indices = [], []
    interaction_names = []

    for _, row in df.iterrows():
        r1 = bool(row.get("receptor_1", False))
        r2 = bool(row.get("receptor_2", False))

        # If Partner 1 is marked as receptor and Partner 2 is not, flip so
        # Partner 2 acts as Sender (ligand) and Partner 1 acts as Receiver (receptor).
        if orient_by_receptor and r1 and not r2:
            s_name, r_name = row["partner_name_2"], row["partner_name_1"]
            s_genes, r_genes = row["genes_list_2"], row["genes_list_1"]
        else:
            s_name, r_name = row["partner_name_1"], row["partner_name_2"]
            s_genes, r_genes = row["genes_list_1"], row["genes_list_2"]

        s_idx = var_index.get_indexer(s_genes)
        r_idx = var_index.get_indexer(r_genes)

        if (s_idx < 0).any() or (r_idx < 0).any():
            raise ValueError(
                f"Missing genes in adata.var_names for interaction {row['id_cp_interaction']}"
            )

        sender_names.append(s_name)
        receiver_names.append(r_name)
        sender_genes_col.append(s_genes)
        receiver_genes_col.append(r_genes)
        sender_indices.append(s_idx)
        receiver_indices.append(r_idx)
        interaction_names.append(f"{s_name}__{r_name}")

    # Assign contiguous 0..L-1 numerical ID
    df["lr_idx"] = np.arange(len(df), dtype=int)
    df["lr_name"] = interaction_names
    df["sender_partner"] = sender_names
    df["receiver_partner"] = receiver_names
    df["sender_genes"] = sender_genes_col
    df["receiver_genes"] = receiver_genes_col

    # Disambiguate any duplicate partner-pair names by appending id_cp_interaction
    if df["lr_name"].duplicated().any():
        dup_mask = df["lr_name"].duplicated(keep=False)
        df.loc[dup_mask, "lr_name"] = (
            df.loc[dup_mask, "lr_name"] + "_" + df.loc[dup_mask, "id_cp_interaction"]
        )

    idx_to_name = dict(zip(df["lr_idx"], df["lr_name"]))
    name_to_idx = dict(zip(df["lr_name"], df["lr_idx"]))
    idx_to_cpdb_id = dict(zip(df["lr_idx"], df["id_cp_interaction"]))

    return LRCatalog(
        df=df,
        n_lr_pairs=len(df),
        idx_to_name=idx_to_name,
        name_to_idx=name_to_idx,
        idx_to_cpdb_id=idx_to_cpdb_id,
        sender_gene_indices=sender_indices,
        receiver_gene_indices=receiver_indices,
    )


def _compute_partner_matrix(
    x_norm: torch.Tensor,
    gene_indices_list: list[np.ndarray],
    complex_agg: str = "min",
) -> torch.Tensor:
    """
    Computes an (N, L) matrix of partner activities across all cells.
    Vectorizes all single-gene monomers together and aggregates multi-subunit complexes.
    """
    n_cells = x_norm.shape[0]
    n_lr = len(gene_indices_list)
    out = x_norm.new_empty((n_cells, n_lr))

    # Fast path: batch-slice all monomeric partners (1 gene) at once
    monomer_lr_cols = [i for i, idx in enumerate(gene_indices_list) if len(idx) == 1]
    if monomer_lr_cols:
        monomer_gene_cols = [gene_indices_list[i][0] for i in monomer_lr_cols]
        out[:, monomer_lr_cols] = x_norm[:, monomer_gene_cols]

    # Complex path: aggregate subunits for heteromeric complexes (2+ genes)
    complex_lr_cols = [i for i, idx in enumerate(gene_indices_list) if len(idx) > 1]
    for i in complex_lr_cols:
        subunits = x_norm[:, gene_indices_list[i]]  # (N, n_subunits)
        if complex_agg == "min":
            out[:, i] = subunits.min(dim=1).values
        elif complex_agg == "mean":
            out[:, i] = subunits.mean(dim=1)
        elif complex_agg == "geomean":
            out[:, i] = torch.exp(torch.log(subunits.clamp_min(1e-8)).mean(dim=1))
        else:
            raise ValueError(f"Unknown complex_agg: {complex_agg}")

    return out


def build_spatial_lr_tensors(
    adata,
    catalog: LRCatalog,
    counts_layer: str,
    lr_data_source: str,
    connectivity_key: str = "spatial_connectivities",
    complex_agg: str = "min",
    score_transform: str = "product",
    remove_self_loops: bool = True,
    keep_all_edges: bool = False,
    device: str | torch.device = "cpu",
    edge_batch_size: int = 4096,
):
    """
    Compute edge-level LR targets without densifying the full expression matrix.

    Returns:
        edge_index:       (2, E_valid) long tensor
        lr_target:        (E_valid, L_valid) float32 tensor
        valid_edge_mask:  NumPy bool array over candidate edges
        valid_lr_mask:    NumPy bool array over catalog LR pairs
    """
    from scipy.sparse import issparse

    if lr_data_source == "counts":
        print(f"Using adata.layers[{counts_layer!r}] for LR scores")
        X_source = adata.layers[counts_layer]
    elif lr_data_source == "X":
        print("Using adata.X for LR scores")
        X_source = adata.X
    else:
        raise ValueError(f"Unknown lr_data_source: {lr_data_source}")

    if edge_batch_size < 1:
        raise ValueError("edge_batch_size must be >= 1")

    if score_transform not in {"product", "sqrt_product"}:
        raise ValueError(f"Unknown score_transform: {score_transform}")

    # Keep sparse inputs sparse; CSR supports efficient row slicing.
    if issparse(X_source):
        X_source = X_source.tocsr()

    # Compact the gene columns to only those needed by the LR catalog.
    # Remap catalog gene indices from adata-wide to compact-matrix indices.
    all_gene_indices = catalog.sender_gene_indices + catalog.receiver_gene_indices
    used_gene_indices = np.unique(
        np.concatenate([idx for idx in all_gene_indices if len(idx) > 0])
    )

    gene_remap = np.full(adata.n_vars, -1, dtype=np.int64)
    gene_remap[used_gene_indices] = np.arange(len(used_gene_indices), dtype=np.int64)

    sender_indices = [gene_remap[idx] for idx in catalog.sender_gene_indices]
    receiver_indices = [gene_remap[idx] for idx in catalog.receiver_gene_indices]

    # Extract directed edges.
    if connectivity_key not in adata.obsp:
        raise KeyError(
            f"{connectivity_key!r} not found in adata.obsp. "
            "Run sq.gr.spatial_neighbors(adata) first."
        )

    adj = adata.obsp[connectivity_key].tocoo()
    row, col = adj.row, adj.col

    if remove_self_loops:
        mask = row != col
        row, col = row[mask], col[mask]

    n_edges = len(row)
    n_lr = catalog.n_lr_pairs
    device = torch.device(device)

    def compute_edge_batch(start, stop):
        """Compute LR scores for a batch without densifying the full dataset."""
        src = row[start:stop]
        dst = col[start:stop]
        n_batch = len(src)

        # Only retrieve cells participating in this batch.
        cells, inverse = np.unique(np.concatenate((src, dst)), return_inverse=True)
        n_cells = len(cells)

        # Slice to participating cells AND LR-relevant genes before densifying.
        X_batch = X_source[cells][:, used_gene_indices]

        if issparse(X_batch):
            X_batch = X_batch.toarray()

        X_batch = torch.as_tensor(X_batch, dtype=torch.float32, device=device)

        ligand = _compute_partner_matrix(X_batch, sender_indices, complex_agg)
        receptor = _compute_partner_matrix(X_batch, receiver_indices, complex_agg)

        src_local = torch.as_tensor(inverse[:n_batch], dtype=torch.long, device=device)
        dst_local = torch.as_tensor(
            inverse[n_batch : n_batch * 2], dtype=torch.long, device=device
        )

        scores = ligand[src_local] * receptor[dst_local]

        if score_transform == "sqrt_product":
            scores = torch.sqrt(scores.clamp_min(0.0))

        return scores

    # Pass 1: identify nonzero edges and LR pairs without storing E x L.
    valid_edge_mask = np.zeros(n_edges, dtype=bool)
    valid_lr_mask = np.zeros(n_lr, dtype=bool)

    for start in range(0, n_edges, edge_batch_size):
        stop = min(start + edge_batch_size, n_edges)
        scores = compute_edge_batch(start, stop)
        nonzero = scores != 0

        # keep_all_edges: an all-zero LR row is a real observation (no signalling
        # between neighbours), so the edge stays in the graph and the target.
        valid_edge_mask[start:stop] = (
            True if keep_all_edges else nonzero.any(dim=1).cpu().numpy()
        )
        valid_lr_mask |= nonzero.any(dim=0).cpu().numpy()

    # Allocate only the final, filtered target matrix.
    n_valid_edges = int(valid_edge_mask.sum())
    n_valid_lr = int(valid_lr_mask.sum())

    lr_target = torch.empty(
        (n_valid_edges, n_valid_lr),
        dtype=torch.float32,
        device=device,
    )
    valid_lr_tensor = torch.as_tensor(valid_lr_mask, dtype=torch.bool, device=device)

    # Pass 2: recompute batches and write directly into the filtered output.
    cursor = 0

    for start in range(0, n_edges, edge_batch_size):
        stop = min(start + edge_batch_size, n_edges)
        keep = valid_edge_mask[start:stop]

        if not keep.any():
            continue

        scores = compute_edge_batch(start, stop)
        keep_tensor = torch.as_tensor(keep, device=device)

        chunk = scores[keep_tensor][:, valid_lr_tensor]
        end = cursor + chunk.shape[0]
        lr_target[cursor:end] = chunk
        cursor = end

    edge_index = torch.as_tensor(
        np.vstack((row[valid_edge_mask], col[valid_edge_mask])),
        dtype=torch.long,
        device=device,
    )

    return edge_index, lr_target, valid_edge_mask, valid_lr_mask
