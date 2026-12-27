import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from snndsvdd import SNNDSVDD, dsvdd_loss

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None

try:
    from train_baseline import GPUBatchLoader, get_cms_data  # type: ignore
except ImportError as exc:
    raise ImportError(
        "Could not import GPUBatchLoader and get_cms_data from train_baseline.py. "
        "Run from the SNN-AE repository root."
    ) from exc


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_physics_metrics(
    bg_scores: np.ndarray,
    sig_scores: np.ndarray,
    target_tpr: float = 0.3,
) -> Dict[str, float]:
    y_true = np.concatenate([
        np.zeros(len(bg_scores), dtype=np.int64),
        np.ones(len(sig_scores), dtype=np.int64),
    ])
    y_score = np.concatenate([bg_scores, sig_scores])

    roc_auc = float(roc_auc_score(y_true, y_score))
    fpr, tpr, _ = roc_curve(y_true, y_score)

    # Background rejection 1/eps_b at target signal efficiency eps_s = 0.3
    idx = int(np.argmin(np.abs(tpr - target_tpr)))
    eps_b = max(float(fpr[idx]), 1e-12)
    inv_eps_b_at_03 = 1.0 / eps_b

    # SIC = eps_s / sqrt(eps_b) over non-degenerate points
    valid = (tpr > 0.0) & (fpr > 0.0)
    if np.any(valid):
        sic = tpr[valid] / np.sqrt(fpr[valid])
        max_sic = float(np.max(sic))
    else:
        max_sic = 0.0

    return {
        "roc_auc": roc_auc,
        "inv_eps_b_at_03": inv_eps_b_at_03,
        "max_sic": max_sic,
    }


@torch.no_grad()
def score_loader(
    model: SNNDSVDD,
    loader: Any,
    device: torch.device,
) -> Tuple[np.ndarray, float]:
    model.eval()
    scores_list: List[np.ndarray] = []
    spk_rates: List[float] = []

    for batch in loader:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        x = x.to(device=device, dtype=torch.float32, non_blocking=True)
        z, avg_spk_rate = model(x)
        s = model.anomaly_score(z).detach().cpu().numpy()
        scores_list.append(s)
        spk_rates.append(float(avg_spk_rate.detach().item()))

    scores = np.concatenate(scores_list, axis=0) if scores_list else np.array([], dtype=np.float32)
    mean_spk_rate = float(np.mean(spk_rates)) if spk_rates else 0.0
    return scores, mean_spk_rate


def extract_eval_loaders(cms_data: Any, batch_size: int) -> Tuple[Any, Any, Dict[str, Any]]:
    """
    Adapts get_cms_data output to (train_loader, bg_val_loader, bsm_signal_loaders).
    Update keys here if Dillon's get_cms_data returns a different tuple/dict layout.
    """
    if isinstance(cms_data, dict):
        train_loader = cms_data["train"]
        bg_val_loader = cms_data.get("val_bg", cms_data.get("test_bg"))
        bsm_loaders = cms_data.get("signals", {})
        return train_loader, bg_val_loader, bsm_loaders

    if isinstance(cms_data, (tuple, list)):
        if len(cms_data) == 3:
            train_data, bg_data, bsm_data = cms_data
            train_loader = GPUBatchLoader(train_data, batch_size=batch_size, shuffle=True) # type: ignore
            bg_val_loader = GPUBatchLoader(bg_data, batch_size=batch_size, shuffle=False) # type: ignore
            if isinstance(bsm_data, dict):
                bsm_loaders = {
                    k: GPUBatchLoader(v, batch_size=batch_size, shuffle=False) # type: ignore
                    for k, v in bsm_data.items()
                }
            else:
                bsm_loaders = {"BSM": GPUBatchLoader(bsm_data, batch_size=batch_size, shuffle=False)} # type: ignore
            return train_loader, bg_val_loader, bsm_loaders

    raise TypeError(f"Unsupported get_cms_data return structure: {type(cms_data)}")


def save_run_config(run_dir: Path, cfg: Dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    if yaml is not None:
        with (run_dir / "args.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    with (run_dir / "args.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def train_one_net(
    net_idx: int,
    args: argparse.Namespace,
    train_loader: Any,
    bg_val_loader: Any,
    bsm_loaders: Dict[str, Any],
    run_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(args.seed + net_idx)

    model = SNNDSVDD(
        input_dim=args.input_dim,
        hidden_dims=(24, 12),
        latent_dim=args.latent_dim,
        num_steps=args.num_steps,
        beta=args.beta,
        thresh=args.thresh,
        readout_mode=args.readout,
        dist_metric=args.dist,
    ).to(device)

    ae_ckpt = Path(args.baseline_dir) / f"net_{net_idx}_weights.pt"
    init_info: Dict[str, Any] = {"checkpoint": str(ae_ckpt), "loaded": []}
    if ae_ckpt.exists():
        init_info = model.load_ae_encoder_weights(
            ae_ckpt,
            scale_final_to_thresh=0.8,
            map_location="cpu",
        )
    elif args.latent_dim == 4:
        raise FileNotFoundError(f"Missing baseline AE weights for Dz=4: {ae_ckpt}")

    # Compute clamped center c AFTER loading AE encoder weights
    model.init_center_from_loader(train_loader, device=device, eps=args.center_eps)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    history: List[Dict[str, Any]] = []
    best_auc = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_stats = {
            "loss_total": 0.0,
            "loss_data": 0.0,
            "loss_var_floor": 0.0,
            "latent_std_mean": 0.0,
            "avg_spk_rate": 0.0,
            "steps": 0,
        }

        for batch in train_loader:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            x = x.to(device=device, dtype=torch.float32, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            z, avg_spk_rate = model(x)
            loss, metrics = dsvdd_loss(
                z=z,
                center=model.center, # type: ignore
                dist_metric=args.dist,
                lambda_var=args.lambda_var,
                gamma=args.gamma,
            )
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            epoch_stats["loss_total"] += metrics["loss_total"]
            epoch_stats["loss_data"] += metrics["loss_data"]
            epoch_stats["loss_var_floor"] += metrics["loss_var_floor"]
            epoch_stats["latent_std_mean"] += metrics["latent_std_mean"]
            epoch_stats["avg_spk_rate"] += float(avg_spk_rate.detach().item())
            epoch_stats["steps"] += 1

        steps = max(epoch_stats["steps"], 1)
        row: Dict[str, Any] = {
            "epoch": epoch,
            "loss_total": epoch_stats["loss_total"] / steps,
            "loss_data": epoch_stats["loss_data"] / steps,
            "loss_var_floor": epoch_stats["loss_var_floor"] / steps,
            "latent_std_mean": epoch_stats["latent_std_mean"] / steps,
            "avg_spk_rate": epoch_stats["avg_spk_rate"] / steps,
        }

        # Validation & BSM sensitivity metrics
        if bg_val_loader is not None and bsm_loaders:
            bg_scores, val_spk_rate = score_loader(model, bg_val_loader, device)
            row["val_spk_rate"] = val_spk_rate
            per_signal: Dict[str, Dict[str, float]] = {}
            for sig_name, sig_loader in bsm_loaders.items():
                sig_scores, _ = score_loader(model, sig_loader, device)
                per_signal[sig_name] = compute_physics_metrics(bg_scores, sig_scores, target_tpr=0.3)
            row["signals"] = per_signal
            mean_auc = float(np.mean([v["roc_auc"] for v in per_signal.values()]))
            mean_inv_eps = float(np.mean([v["inv_eps_b_at_03"] for v in per_signal.values()]))
            mean_sic = float(np.mean([v["max_sic"] for v in per_signal.values()]))
            row["mean_roc_auc"] = mean_auc
            row["mean_inv_eps_b_at_03"] = mean_inv_eps
            row["mean_max_sic"] = mean_sic

            if mean_auc > best_auc:
                best_auc = mean_auc
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            mean_auc = -1.0
            mean_inv_eps = 0.0
            mean_sic = 0.0

        history.append(row)
        collapse_flag = row["avg_spk_rate"] <= 0.05 or row["latent_std_mean"] < args.gamma
        print(
            f"[net {net_idx} | ep {epoch:03d}/{args.epochs:03d}] "
            f"loss={row['loss_total']:.4f} var_pen={row['loss_var_floor']:.4f} "
            f"std={row['latent_std_mean']:.4f} spk={row['avg_spk_rate']:.4f} "
            f"auc={mean_auc:.4f} 1/eb@0.3={mean_inv_eps:.1f} sic={mean_sic:.2f}"
            f"{' [COLLAPSE_WARN]' if collapse_flag else ''}",
            flush=True,
        )

    weights_path = run_dir / f"net_{net_idx}_weights.pt"
    torch.save(best_state if best_state is not None else model.state_dict(), weights_path)

    net_report = {
        "net_idx": net_idx,
        "init_info": init_info,
        "center": model.center.detach().cpu().tolist(), # type: ignore
        "best_mean_roc_auc": best_auc,
        "history": history,
    }
    with (run_dir / f"metrics_net_{net_idx}.json").open("w", encoding="utf-8") as f:
        json.dump(net_report, f, indent=2)

    return net_report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train collapse-proof SNN Deep SVDD on CMS ADC2021.")
    p.add_argument("--latent_dim", type=int, default=4, choices=[4, 10, 16])
    p.add_argument("--readout", type=str, default="membrane", choices=["membrane", "spike"])
    p.add_argument("--dist", type=str, default="l2", choices=["l1", "l2"])
    p.add_argument("--input_dim", type=int, default=19)
    p.add_argument("--num_steps", type=int, default=20)
    p.add_argument("--beta", type=float, default=0.9)
    p.add_argument("--thresh", type=float, default=1.2)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--num_nets", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--lambda_var", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=0.1)
    p.add_argument("--center_eps", type=float, default=0.05)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--baseline_dir", type=str, default="baseline/snn-ae")
    p.add_argument("--runs_dir", type=str, default="runs")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.readout == "spike" and args.dist != "l1":
        raise ValueError("Spike readout requires --dist l1.")

    device = torch.device(args.device)
    run_name = f"dsvdd_{args.readout}_{args.dist}_dz{args.latent_dim}"
    run_dir = Path(args.runs_dir) / run_name
    save_run_config(run_dir, vars(args))

    cms_data = get_cms_data()
    train_loader, bg_val_loader, bsm_loaders = extract_eval_loaders(cms_data, args.batch_size)

    reports = []
    for net_idx in range(args.num_nets):
        reports.append(
            train_one_net(
                net_idx=net_idx,
                args=args,
                train_loader=train_loader,
                bg_val_loader=bg_val_loader,
                bsm_loaders=bsm_loaders,
                run_dir=run_dir,
                device=device,
            )
        )

    summary = {
        "run_name": run_name,
        "num_nets": args.num_nets,
        "best_mean_roc_aucs": [r["best_mean_roc_auc"] for r in reports],
        "mean_best_roc_auc": float(np.mean([r["best_mean_roc_auc"] for r in reports])),
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore::SyntaxWarning")
    main()