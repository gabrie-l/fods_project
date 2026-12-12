"""Build and load the multi-slice cache used by train_multislice.py / evaluate_multislice.py.

One cache folder holds, for each of the 16 MERFISH slices, everything a model needs (log-expression and counts of the
model genes, the 6-nearest-neighbour graph, ligand/receptor partner activities, annotations), plus a meta file with
the gene list, the LR pairs, the per-pair target scale and the train/val/test split. Genes, HVGs, LR-pair filtering
and target scaling are all decided on the TRAIN slices only.

    python multislice_data.py --config configs/merfish_multislice.yaml
"""
import argparse
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import squidpy as sq
import torch
import yaml

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))
from utils import _compute_partner_matrix, build_lr_catalog, get_gene_orthologues, map_adata_to_cellphonedb  # noqa: E402

OBS_COLS = ["region", "cell_class", "anatomical_layer", "mucosal_pseudospace", "cellcharter_name"]


def _dense(m):
    return np.asarray(m.toarray() if sp.issparse(m) else m, dtype=np.float32)


def build_cache(cfg):
    d, s = cfg["data"], cfg["spatial_lr"]
    cache = Path(d["cache_dir"]); cache.mkdir(parents=True, exist_ok=True)
    print("reading", d["h5ad_path"], flush=True)
    full = sc.read_h5ad(d["h5ad_path"])
    slices = sorted(full.obs[d["sample_col"]].astype(str).unique())
    val, test = cfg["splits"]["val"], cfg["splits"]["test"]
    assert set(val + test) <= set(slices), "split names not in data"
    train = [x for x in slices if x not in val + test]
    split_of = {**{x: "train" for x in train}, **{x: "val" for x in val}, **{x: "test" for x in test}}
    print(f"{len(slices)} slices -> {len(train)} train / {len(val)} val / {len(test)} test", flush=True)
    slice_arr = full.obs[d["sample_col"]].astype(str).to_numpy()

    # 1. Mouse -> human gene names, once, on a dummy object that only carries var_names.
    dummy = ad.AnnData(np.zeros((1, full.n_vars), dtype=np.float32), var=pd.DataFrame(index=full.var_names.copy()))
    dummy_h = get_gene_orthologues(dummy)
    assert dummy_h.n_vars == full.n_vars, "orthologue mapping dropped genes"
    human = list(dummy_h.var_names)
    mouse = list(full.var_names)

    # 2. HVGs on the TRAIN slices only (batch-aware, as before).
    tr_mask = np.isin(slice_arr, train)
    tr_ad = full[tr_mask].copy()
    sc.pp.highly_variable_genes(tr_ad, n_top_genes=d["hvg_genes"], batch_key=d["sample_col"])
    hvg = tr_ad.var["highly_variable"].to_numpy(bool).copy(); del tr_ad
    print("HVGs:", int(hvg.sum()), flush=True)

    # 3. CellPhoneDB pairs available on the panel, and the catalog of ligand/receptor gene indices.
    _, lr_pairs_df, _ = map_adata_to_cellphonedb(zip_path=d["cpdb_zip_path"], adata=dummy_h, gene_col=d["gene_col"])
    active_pairs = lr_pairs_df[lr_pairs_df["both_partners_complete_in_adata"]].copy()
    cat = build_lr_catalog(active_pairs, dummy_h, orient_by_receptor=True)
    L = cat.n_lr_pairs
    print("catalog LR pairs:", L, flush=True)

    # 4. Per slice: kNN graph + ligand / receptor partner activities for every catalog pair.
    per = {}
    n_edge_nz = np.zeros(L); n_edge = 0; ysum = np.zeros(L); ysq = np.zeros(L)
    for name in slices:
        sub = full[slice_arr == name].copy()
        sq.gr.spatial_neighbors(sub, coord_type="generic", n_neighs=s["n_neighs"], spatial_key=d["spatial_key"])
        adj = sub.obsp["spatial_connectivities"].tocoo()
        keep = adj.row != adj.col
        src, dst = adj.row[keep].astype(np.int64), adj.col[keep].astype(np.int64)
        X = torch.tensor(_dense(sub.X))
        lig = _compute_partner_matrix(X, cat.sender_gene_indices, s["complex_agg"]).numpy()
        rec = _compute_partner_matrix(X, cat.receiver_gene_indices, s["complex_agg"]).numpy()
        per[name] = dict(sub=sub, src=src, dst=dst, lig=lig, rec=rec)
        if split_of[name] == "train":
            for a in range(0, len(src), 200000):
                p = lig[src[a:a + 200000]] * rec[dst[a:a + 200000]]
                n_edge_nz += (p > 0).sum(0); y = np.sqrt(np.clip(p, 0, None)).astype(np.float64)
                ysum += y.sum(0); ysq += (y ** 2).sum(0); n_edge += len(y)
        print(f"  {name}: {sub.n_obs} cells, {len(src)} edges", flush=True)

    # 5. LR pairs kept (decided on train edges), target scale = train std of sqrt(ligand x receptor).
    frac = n_edge_nz / n_edge
    keep_lr = np.flatnonzero(frac >= s["min_lr_edge_frac"])
    names_all = [cat.idx_to_name[i] for i in range(L)]
    pair_names = [names_all[i] for i in keep_lr]
    mean = ysum[keep_lr] / n_edge
    scale = np.sqrt(np.clip(ysq[keep_lr] / n_edge - mean ** 2, 1e-12, None)).astype(np.float32)
    print(f"LR pairs kept: {len(keep_lr)} of {L}", flush=True)

    # 6. Model genes = HVG (train) + partner genes of kept LR pairs.
    gmask = hvg.copy()
    if d["include_lr_genes"]:
        extra = np.unique(np.concatenate([cat.sender_gene_indices[i] for i in keep_lr] + [cat.receiver_gene_indices[i] for i in keep_lr]))
        print(f"model genes: {int(gmask.sum())} HVG + {int((~gmask[extra]).sum())} LR partner genes", flush=True)
        gmask[extra] = True
    gidx = np.flatnonzero(gmask)

    # 7. Write one file per slice + meta.
    for name, v in per.items():
        sub = v["sub"]
        counts = _dense(sub.layers[d["counts_layer"]][:, gidx])
        obs = pd.DataFrame({"slice": name, "split": split_of[name],
                            "ct": sub.obs[d["ct_col"]].astype(str).replace("nan", "Unassigned").to_numpy()}, index=sub.obs_names)
        for c in OBS_COLS:
            obs[c] = sub.obs[c].astype(str).to_numpy() if c != "mucosal_pseudospace" else sub.obs[c].to_numpy(float)
        xyz = np.asarray(sub.obsm[d["spatial_key"]]); obs["x"], obs["y"] = xyz[:, 0], xyz[:, 1]
        torch.save({"name": name, "split": split_of[name], "x": torch.tensor(_dense(sub.X[:, gidx])),
                    "counts": torch.tensor(counts).to(torch.int16), "edge_index": torch.tensor(np.vstack([v["src"], v["dst"]])),
                    "lig": torch.tensor(v["lig"][:, keep_lr]), "rec": torch.tensor(v["rec"][:, keep_lr]), "obs": obs},
                   cache / f"{name}.pt")
    meta = {"slices": slices, "split_of": split_of, "train": train, "val": val, "test": test,
            "genes_mouse": [mouse[i] for i in gidx], "genes_human": [human[i] for i in gidx], "hvg_mask_in_model_genes": hvg[gidx],
            "lr_pair_names": pair_names, "lr_edge_frac_train": frac[keep_lr].astype(np.float32), "lr_col_scale": torch.tensor(scale)[None],
            "lr_catalog": cat.df.iloc[keep_lr].reset_index(drop=True).drop(columns=["lr_idx"], errors="ignore"), "config": cfg}
    torch.save(meta, cache / "meta.pt")
    print("cache written to", cache, flush=True)


def load_meta(cfg):
    return torch.load(Path(cfg["data"]["cache_dir"]) / "meta.pt", weights_only=False)


def load_slice(cfg, name):
    return torch.load(Path(cfg["data"]["cache_dir"]) / f"{name}.pt", weights_only=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/merfish_multislice.yaml")
    build_cache(yaml.safe_load(open(ap.parse_args().config)))
