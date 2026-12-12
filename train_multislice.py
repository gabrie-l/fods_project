"""Train SpatialEdgeModel on several MERFISH slices (train/val split from configs/merfish_multislice.yaml).

One optimiser step = one full train slice (all its cells and edges, full-graph forward). One epoch = one step on each
train slice, in random order. Validation (every `val_every` epochs) = the validation slices; early stopping and the
saved checkpoint use cells-weighted ZINB NLL + lambda_lr x LR MSE on them. Test slices are never touched here.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from multislice_data import load_meta, load_slice
from prototype_model import SpatialEdgeModel, zinb_nll

ACTIVE_STD = 1e-2


def to_dev(sl, dev):
    out = {"name": sl["name"], "x": sl["x"].to(dev), "counts": sl["counts"].to(dev), "edge_index": sl["edge_index"].to(dev),
           "lig": sl["lig"].to(dev), "rec": sl["rec"].to(dev)}
    return out


def lr_target(sl, scale):
    src, dst = sl["edge_index"]
    return torch.sqrt((sl["lig"][src] * sl["rec"][dst]).clamp_min(0.0)) / scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default="configs/merfish_multislice.yaml")
    ap.add_argument("--decoder-input"); ap.add_argument("--lambda-lr", type=float); ap.add_argument("--n-programs", type=int)
    ap.add_argument("--edge-norm"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--lr", type=float)
    ap.add_argument("--n-epochs", type=int); ap.add_argument("--patience", type=int); ap.add_argument("--run-tag", default="")
    ap.add_argument("--model-dir")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for k, sec, key in [("decoder_input", "model", "decoder_input"), ("n_programs", "model", "n_programs"), ("edge_norm", "model", "edge_norm"),
                        ("lambda_lr", "training", "lambda_lr"), ("lr", "training", "lr"), ("n_epochs", "training", "n_epochs"),
                        ("patience", "training", "patience")]:
        if getattr(a, k) is not None:
            cfg[sec][key] = getattr(a, k)
    if a.model_dir:
        cfg["outputs"]["model_dir"] = a.model_dir
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    m_cfg, t_cfg = cfg["model"], cfg["training"]
    dev = torch.device("cuda" if t_cfg["device"] == "auto" and torch.cuda.is_available() else "cpu")
    run = f"{m_cfg['decoder_input']}_lambda_lr={t_cfg['lambda_lr']}_K{m_cfg['n_programs']}_norm={m_cfg['edge_norm']}_s{a.seed}{a.run_tag}"
    out_dir = Path(cfg["outputs"]["model_dir"]) / cfg["data"]["name"] / run; out_dir.mkdir(parents=True, exist_ok=True)
    print(f"run {run} on {dev}", flush=True)

    meta = load_meta(cfg)
    scale = meta["lr_col_scale"].to(dev)
    train = [to_dev(load_slice(cfg, n), dev) for n in meta["train"]]
    val = [to_dev(load_slice(cfg, n), dev) for n in meta["val"]]
    n_genes, n_lr = train[0]["x"].shape[1], train[0]["lig"].shape[1]
    print(f"{len(train)} train slices ({sum(s['x'].shape[0] for s in train)} cells), {len(val)} val slices "
          f"({sum(s['x'].shape[0] for s in val)} cells); {n_genes} genes, {n_lr} LR pairs", flush=True)

    model = SpatialEdgeModel(n_genes=n_genes, n_lr_pairs=n_lr, n_programs=m_cfg["n_programs"], n_intrinsic=m_cfg["n_intrinsic"],
                             input_type=m_cfg["input_type"], decoder_input=m_cfg["decoder_input"], hidden_dim=m_cfg["hidden_dim"],
                             activation=m_cfg["activation"], edge_norm=m_cfg["edge_norm"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=float(t_cfg["lr"]))
    lam, patience, min_delta, val_every = float(t_cfg["lambda_lr"]), int(t_cfg["patience"]), float(t_cfg["min_delta"]), int(t_cfg["val_every"])
    hist = {k: [] for k in ["train_zinb", "train_lr", "active_programs", "val_epoch", "val_total", "val_zinb", "val_lr", "val_lr_r2"]}
    best, bad, best_epoch, t0 = float("inf"), 0, 0, time.time()
    val_var = float(torch.cat([lr_target(s, scale) for s in val]).var(dim=0, unbiased=False).mean())

    for epoch in range(1, int(t_cfg["n_epochs"]) + 1):
        model.train()
        zs = torch.zeros(model.n_programs, device=dev); zq = torch.zeros_like(zs); zn = 0; sz = sl_ = 0.0
        for i in np.random.permutation(len(train)):
            s = train[i]
            o = model(s["x"], s["counts"], s["edge_index"])
            l_expr = zinb_nll(s["counts"], o["mu"], o["theta"], o["zi_logits"])
            l_lr = F.mse_loss(o["lr_pred"], lr_target(s, scale))
            loss = l_expr + lam * l_lr
            opt.zero_grad(); loss.backward(); opt.step()
            sz += l_expr.item(); sl_ += l_lr.item()
            with torch.no_grad():
                z = o["z"].detach(); zs += z.sum(0); zq += (z ** 2).sum(0); zn += z.shape[0]
        zm = zs / zn; zstd = (zq / zn - zm ** 2).clamp_min(0).sqrt()
        hist["train_zinb"].append(sz / len(train)); hist["train_lr"].append(sl_ / len(train)); hist["active_programs"].append(int((zstd > ACTIVE_STD).sum()))

        if epoch % val_every and epoch != 1:
            continue
        model.eval(); nll = mse = 0.0; nc = ne = 0
        with torch.no_grad():
            for s in val:
                o = model(s["x"], s["counts"], s["edge_index"])
                n, e = s["x"].shape[0], s["edge_index"].shape[1]
                nll += zinb_nll(s["counts"], o["mu"], o["theta"], o["zi_logits"]).item() * n
                mse += F.mse_loss(o["lr_pred"], lr_target(s, scale)).item() * e; nc += n; ne += e
        v_zinb, v_lr = nll / nc, mse / ne; mon = v_zinb + lam * v_lr
        for k, v in zip(["val_epoch", "val_total", "val_zinb", "val_lr", "val_lr_r2"], [epoch, mon, v_zinb, v_lr, 1 - v_lr / val_var]):
            hist[k].append(v)
        if mon < best - min_delta:
            best, bad, best_epoch = mon, 0, epoch; torch.save(model.state_dict(), out_dir / "best_model.pt")
        else:
            bad += val_every if epoch > 1 else 1
        if epoch % 20 == 0 or epoch == 1:
            print(f"ep {epoch:5d} | train zinb {hist['train_zinb'][-1]:.4f} lr {hist['train_lr'][-1]:.4f} | val zinb {v_zinb:.4f} lr {v_lr:.4f} "
                  f"R2 {hist['val_lr_r2'][-1]:.3f} | active {hist['active_programs'][-1]}/{model.n_programs} | best@{best_epoch} | {time.time() - t0:.0f}s", flush=True)
        if bad >= patience:
            print(f"early stop at epoch {epoch} (best epoch {best_epoch})", flush=True); break

    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=dev)); model.eval()
    hist.update(best_epoch=best_epoch, epochs=len(hist["train_zinb"]), seconds=time.time() - t0)
    torch.save({"config": cfg, "run": run, "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "history": hist,
                "l": model.l.detach().cpu(), "lr_loadings": F.softplus(model.l.detach()).cpu(), "lr_col_scale": meta["lr_col_scale"],
                "lr_pair_names": meta["lr_pair_names"], "genes": meta["genes_mouse"], "splits": meta["split_of"]}, out_dir / "posterior_results.pt")
    (out_dir / "history.json").write_text(json.dumps(hist))
    print(f"done: {run}: best epoch {best_epoch}, val total {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
