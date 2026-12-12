# RotationNet: training on a new dataset

RotationNet learns *spatial edge programs* from imaging-based spatial transcriptomics. Each cell is linked to its 6 nearest neighbours; every directed edge (sender → receiver) gets a non-negative activity on each of K programs. A program is a recipe over ligand–receptor (LR) pairs. The programs are fitted with two losses: the edge's observed LR scores (`sqrt(ligand_sender × receptor_receiver)`) are reconstructed from the program activities, and each cell's expression is reconstructed (ZINB) from the programs it sends and receives plus an embedding of its own expression. Cell-type labels are never used for training.

## Files

| file | role |
|---|---|
| `multislice_data.py` | builds the data cache (graphs, LR scores, model genes) from an `.h5ad` file |
| `train_multislice.py` | trains one model on the training slices, early-stops on the validation slices |
| `prototype_model.py` | the model (`SpatialEdgeModel`) and the ZINB loss |
| `utils.py` | CellPhoneDB parsing, LR catalog, mouse → human gene mapping |
| `configs/merfish_multislice.yaml` | all data and training settings |

## Environment

Python 3.13 with: `torch` 2.14, `scanpy` 1.11, `squidpy` 1.8, `anndata` 0.12, `numpy` 2.4, `pandas` 3.0, `scipy` 1.17, `scikit-learn`, `PyYAML`, `gprofiler-official` 1.0. The mouse → human gene mapping queries g:Profiler, so the cache step needs internet access. A GPU is recommended for training; the code falls back to CPU.

Run every command from the folder that contains these files (paths in the config are relative to it, except the two input files).

## 1. Prepare your data

You need one `.h5ad` file containing **all slices** of the experiment, with:

| what | where (default name in the config) |
|---|---|
| log-normalised expression, used as model input | `.X` |
| raw integer counts (must fit in int16), used by the ZINB likelihood | `.layers["raw_counts"]` (`counts_layer`) |
| slice / sample identifier | `.obs["dataset_slice"]` (`sample_col`) |
| cell-type label, stored for interpretation only | `.obs[ct_col]` |
| x, y coordinates | `.obsm["X_spatial"]` (`spatial_key`) |
| gene symbols | `.var_names` |

You also need the CellPhoneDB v5 database as a zip (`cellphonedb.zip`, containing `gene_table.csv`, `protein_table.csv`, `complex_composition_table.csv`, `multidata_table.csv`, `interaction_table.csv`).

Two things in `multislice_data.py` are specific to the MERFISH colon data and need a one-line edit for another dataset:

* `OBS_COLS` (near the top) lists `.obs` columns that are copied into the cache for later analysis: `region`, `cell_class`, `anatomical_layer`, `mucosal_pseudospace`, `cellcharter_name`. Training does not use them. Set it to the columns you have, or to `[]`. If `mucosal_pseudospace` stays in the list it is cast to float.
* Gene names are mapped from **mouse** to human symbols (CellPhoneDB is human) in step 1 of `build_cache`: `dummy_h = get_gene_orthologues(dummy)`. For human data replace that line with `dummy_h = dummy`. This path has not been tested.

## 2. Edit the config

Copy `configs/merfish_multislice.yaml` and set:

* `data.name`, `data.h5ad_path`, `data.cpdb_zip_path`, `data.cache_dir`: names and absolute paths of your inputs and the cache folder.
* `data.sample_col`, `ct_col`, `spatial_key`, `counts_layer`: the names from the table above. `gene_col` is the CellPhoneDB gene naming (`hgnc_symbol`).
* `data.hvg_genes`: number of highly variable genes (chosen on training slices only). With `include_lr_genes: true` the partner genes of every kept LR pair are added.
* `splits.val`, `splits.test`: lists of slice names. Every other slice is a training slice. At least one validation slice is required; the test list is not used during training and may be left empty. Hold out slices from every batch or region you want the model to generalise to.
* `spatial_lr.n_neighs`: neighbours per cell (6); `min_lr_edge_frac`: an LR pair is kept if it is nonzero on at least this fraction of training edges (0.001).
* `model` and `training`: network size and optimiser. `lambda_lr`, `n_programs`, `decoder_input` and `edge_norm` can also be set on the command line (below).

## 3. Build the cache

```bash
python multislice_data.py --config configs/my_dataset.yaml
```

This reads the whole `.h5ad`, selects highly variable genes on the training slices, builds the neighbour graph of each slice with Squidpy, matches the CellPhoneDB pairs to your genes, drops rare LR pairs, and writes one `<slice>.pt` file per slice plus `meta.pt` to `cache_dir`. The colon data (434k cells, 16 slices) used up to 128 GB of memory for this step.

## 4. Train

```bash
python train_multislice.py -c configs/my_dataset.yaml \
    --decoder-input with_intrinsic --lambda-lr 3 --n-programs 32 --edge-norm batch --seed 1
```

One optimiser step is a full training slice (all its cells and edges); one epoch is one step on each training slice. Every `val_every` epochs the validation slices are scored (ZINB loss + λ × LR loss). The checkpoint with the best validation score is kept, and training stops after `patience` epochs without improvement. The log reports validation LR R² and the number of active programs. All training slices are held on the device at once, so GPU (or CPU) memory must fit them.

Flags: `--decoder-input` (`with_intrinsic` also feeds the cell's own expression to the decoder; `edges_only` does not), `--lambda-lr` (weight of the LR loss), `--n-programs` (K), `--edge-norm` (`batch` or `none`), `--seed`, `--lr`, `--n-epochs`, `--patience`, `--model-dir`, `--run-tag`.

The final report used `with_intrinsic`, λ = 3, K = 32, `batch`. For a new dataset, train a few values of λ and K with two seeds each and compare them on the **validation** slices (LR R² and the ZINB gain over a per-cell-type baseline, with every program active). Keep the test slices for the final score. The evaluation and model-selection scripts used for that comparison are not part of this repository.

Outputs go to `<outputs.model_dir>/<data.name>/<run>/`:

* `best_model.pt`: weights at the best validation epoch
* `posterior_results.pt`: config, `lr_loadings` (K × number of LR pairs, the program recipes), `lr_col_scale` (per-pair target scale), `lr_pair_names`, gene list, split of each slice, training history
* `history.json`: training curves

## 5. Use the trained model

```python
import torch
from prototype_model import SpatialEdgeModel
from multislice_data import load_slice

run = "artifacts_multislice/<data.name>/<run>"
info = torch.load(f"{run}/posterior_results.pt", weights_only=False)
cfg, m = info["config"], info["config"]["model"]
state = torch.load(f"{run}/best_model.pt", map_location="cpu")
model = SpatialEdgeModel(n_genes=state["cell_decoder.fc2.bias"].shape[0], n_lr_pairs=state["l"].shape[1],
                         activation=m["activation"], input_type=m["input_type"], decoder_input=m["decoder_input"],
                         n_programs=m["n_programs"], n_intrinsic=m["n_intrinsic"], hidden_dim=m["hidden_dim"],
                         edge_norm=m["edge_norm"])
model.load_state_dict(state); model.eval()

s = load_slice(cfg, "<slice name>")
with torch.no_grad():
    out = model(s["x"], s["counts"].float(), s["edge_index"])
# out["z"]      edges x K   program activity of every edge (s["edge_index"][0] = sender, [1] = receiver)
# out["z_out"]  cells x K   mean activity over the edges a cell sends
# out["z_in"]   cells x K   mean activity over the edges a cell receives
# out["mu"]     cells x genes   reconstructed expression
# predicted LR score of edge e for pair l: (out["z"] @ info["lr_loadings"] * info["lr_col_scale"])[e, l]
```

`load_slice` reads the cache from `cfg["data"]["cache_dir"]`, relative to the current folder. Programs are read through `lr_loadings` (z-score each LR pair across programs to see which pairs are specific to a program) and through the cell types or tissue positions of the cells that send and receive them; cell-type labels are in `s["obs"]["ct"]`.
