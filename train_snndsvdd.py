import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from config import OUT_DIR
from snndsvdd import SNNDSVDD, dsvdd_loss, spk_floor_loss
from train_baseline import GPUBatchLoader, build_dataloaders

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None

SIGNAL_KEYS = ("A4l", "h0", "hc", "LQ")
EXPECTED_INPUT_DIM = 19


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

    idx = int(np.argmin(np.abs(tpr - target_tpr)))
    eps_b = max(float(fpr[idx]), 1e-12)
    inv_eps_b_at_03 = 1.0 / eps_b

    valid = (tpr > 0.0) & (fpr > 0.0)
    max_sic = float(np.max(tpr[valid] / np.sqrt(fpr[valid]))) if np.any(valid) else 0.0

    return {
        "roc_auc": roc_auc,
        "inv_roc_auc": 1.0 - roc_auc,
        "inv_eps_b_at_03": inv_eps_b_at_03,
        "max_sic": max_sic,
    }


@torch.no_grad()
def score_labeled_loader(
    model: SNNDSVDD,
    loader: GPUBatchLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    scores_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []
    spk_rates: List[float] = []

    for x, y in loader:
        x = x.to(device=device, dtype=torch.float32, non_blocking=True)
        z, avg_spk_rate = model(x)
        if hasattr(model, "anomaly_score"):
            s = model.anomaly_score(z).detach().cpu().numpy()  # type: ignore[attr-defined]
        else:
            diff = z - model.center.unsqueeze(0)  # type: ignore[attr-defined]
            s = (
                (diff ** 2).sum(dim=-1).detach().cpu().numpy()
                if model.dist_metric == "l2"  # type: ignore[attr-defined]
                else diff.abs().sum(dim=-1).detach().cpu().numpy()
            )
        scores_list.append(s)
        labels_list.append(y.detach().cpu().numpy())
        spk_rates.append(float(avg_spk_rate.detach().item()))

    scores = np.concatenate(scores_list, axis=0) if scores_list else np.array([], dtype=np.float32)
    labels = np.concatenate(labels_list, axis=0) if labels_list else np.array([], dtype=np.float32)
    mean_spk_rate = float(np.mean(spk_rates)) if spk_rates else 0.0
    return scores, labels, mean_spk_rate


def save_run_config(run_dir: Path, cfg: Dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    if yaml is not None:
        with (run_dir / "args.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    with (run_dir / "args.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def resolve_baseline_ckpt(baseline_dir: str, net_idx: int) -> Path:
    candidates = [
        Path(baseline_dir) / f"net_{net_idx}_weights.pt",
        Path(OUT_DIR) / "snn-ae" / f"net_{net_idx}_weights.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def train_one_net(
    net_idx: int,
    args: argparse.Namespace,
    input_dim: int,
    loaders: Dict[str, GPUBatchLoader],
    run_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(args.seed + net_idx)

    model = SNNDSVDD(
        input_dim=input_dim,
        hidden_dims=(24, 12),
        latent_dim=args.latent_dim,
        num_steps=args.num_steps,
        beta=args.beta,
        thresh=args.thresh,
        readout_mode=args.readout,
        dist_metric=args.dist,
    ).to(device)

    ae_ckpt = resolve_baseline_ckpt(args.baseline_dir, net_idx)
    init_info: Dict[str, Any] = {
        "checkpoint": str(ae_ckpt),
        "loaded": [],
        "skipped": args.no_ae_init,
    }
    if not args.no_ae_init:
        if ae_ckpt.exists():
            init_info = model.load_ae_encoder_weights(
                ae_ckpt,
                scale_final_to_thresh=0.8,
                map_location="cpu",
            )
            init_info["skipped"] = False
            if args.latent_dim == 4:
                loaded_set = set(init_info.get("loaded", []))
                required = {0, 2, 4}
                if not required.issubset(loaded_set):
                    raise RuntimeError(
                        f"Strict Dz=4 AE weight load failed for {ae_ckpt}: loaded={init_info.get('loaded')}"
                    )
        elif args.latent_dim == 4:
            raise FileNotFoundError(f"Missing baseline AE weights for Dz=4: {ae_ckpt}")

    # Compute clamped center c AFTER loading AE encoder weights
    model.init_center_from_loader(loaders["train"], device=device, eps=args.center_eps)
    c_vec = model.center.detach().cpu()  # type: ignore[attr-defined]
    print(
        f"[net {net_idx}] init center norm={c_vec.norm().item():.4f} "
        f"vals={[round(v, 4) for v in c_vec.tolist()]}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    history: List[Dict[str, Any]] = []
    best_auc = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        freeze_now = epoch <= args.freeze_encoder_epochs
        for param in model.encoder_layers.parameters():
            param.requires_grad = not freeze_now

        model.train()
        epoch_stats = {
            "loss_total": 0.0,
            "loss_data": 0.0,
            "loss_var_floor": 0.0,
            "loss_spk_floor": 0.0,
            "latent_std_mean": 0.0,
            "avg_spk_rate": 0.0,
            "spk1_rate": 0.0,
            "spk2_rate": 0.0,
            "steps": 0,
        }

        for x, _ in loaders["train"]:
            x = x.to(device=device, dtype=torch.float32, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if hasattr(model, "forward_with_rates"):
                z, avg_spk_rate, spk1_rate, spk2_rate = model.forward_with_rates(x)  # type: ignore[attr-defined]
            else:
                z, avg_spk_rate = model(x)
                spk1_rate = avg_spk_rate
                spk2_rate = avg_spk_rate

            loss, metrics = dsvdd_loss(
                z=z,
                center=model.center,  # type: ignore[attr-defined]
                dist_metric=args.dist,
                lambda_var=args.lambda_var,
                gamma=args.gamma,
            )

            spk_floor_pen = torch.zeros((), device=device, dtype=loss.dtype)
            if args.lambda_spk > 0.0:
                spk_floor_pen = spk_floor_loss(
                    spk1_rate=spk1_rate,
                    spk2_rate=spk2_rate,
                    min_rate=args.spk_floor,
                    per_layer=args.spk_floor_per_layer,
                )
                loss = loss + args.lambda_spk * spk_floor_pen

            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            epoch_stats["loss_total"] += float(loss.detach().item())
            epoch_stats["loss_data"] += metrics["loss_data"]
            epoch_stats["loss_var_floor"] += metrics["loss_var_floor"]
            epoch_stats["loss_spk_floor"] += float(spk_floor_pen.detach().item())
            epoch_stats["latent_std_mean"] += metrics["latent_std_mean"]
            epoch_stats["avg_spk_rate"] += float(avg_spk_rate.detach().item())
            epoch_stats["spk1_rate"] += float(spk1_rate.detach().item())
            epoch_stats["spk2_rate"] += float(spk2_rate.detach().item())
            epoch_stats["steps"] += 1

        steps = max(epoch_stats["steps"], 1)
        row: Dict[str, Any] = {
            "epoch": epoch,
            "frozen_encoder": freeze_now,
            "loss_total": epoch_stats["loss_total"] / steps,
            "loss_data": epoch_stats["loss_data"] / steps,
            "loss_var_floor": epoch_stats["loss_var_floor"] / steps,
            "loss_spk_floor": epoch_stats["loss_spk_floor"] / steps,
            "latent_std_mean": epoch_stats["latent_std_mean"] / steps,
            "avg_spk_rate": epoch_stats["avg_spk_rate"] / steps,
            "spk1_rate": epoch_stats["spk1_rate"] / steps,
            "spk2_rate": epoch_stats["spk2_rate"] / steps,
        }

        per_signal: Dict[str, Dict[str, float]] = {}
        spk_rates_eval: List[float] = []
        for sig in SIGNAL_KEYS:
            scores, labels, spk_rate = score_labeled_loader(model, loaders[sig], device)
            spk_rates_eval.append(spk_rate)
            bg_scores = scores[labels == 0]
            sig_scores = scores[labels == 1]
            per_signal[sig] = compute_physics_metrics(bg_scores, sig_scores, target_tpr=0.3)

        row["eval_spk_rate"] = float(np.mean(spk_rates_eval)) if spk_rates_eval else 0.0
        row["signals"] = per_signal
        mean_auc = float(np.mean([v["roc_auc"] for v in per_signal.values()]))
        mean_inv_auc = float(np.mean([v["inv_roc_auc"] for v in per_signal.values()]))
        mean_inv_eps = float(np.mean([v["inv_eps_b_at_03"] for v in per_signal.values()]))
        mean_sic = float(np.mean([v["max_sic"] for v in per_signal.values()]))
        row["mean_roc_auc"] = mean_auc
        row["mean_inv_roc_auc"] = mean_inv_auc
        row["mean_inv_eps_b_at_03"] = mean_inv_eps
        row["mean_max_sic"] = mean_sic

        if mean_auc > best_auc:
            best_auc = mean_auc
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        history.append(row)
        collapse_flag = row["avg_spk_rate"] <= 0.05 or row["latent_std_mean"] < args.gamma
        print(
            f"[net {net_idx} | ep {epoch:03d}/{args.epochs:03d}] "
            f"loss={row['loss_total']:.4f} var_pen={row['loss_var_floor']:.4f} "
            f"spk_pen={row['loss_spk_floor']:.4f} std={row['latent_std_mean']:.4f} "
            f"spk={row['avg_spk_rate']:.4f} (s1={row['spk1_rate']:.4f}, s2={row['spk2_rate']:.4f}) "
            f"auc={mean_auc:.4f} (1-auc={mean_inv_auc:.4f}) "
            f"1/eb@0.3={mean_inv_eps:.1f} sic={mean_sic:.2f}"
            f"{' [COLLAPSE_WARN]' if collapse_flag else ''}",
            flush=True,
        )

    weights_path = run_dir / f"net_{net_idx}_weights.pt"
    torch.save(best_state if best_state is not None else model.state_dict(), weights_path)

    net_report = {
        "net_idx": net_idx,
        "input_dim": input_dim,
        "init_info": init_info,
        "center": model.center.detach().cpu().tolist(),  # type: ignore[attr-defined]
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
    p.add_argument("--num_events_per_class", type=int, default=100000)
    p.add_argument("--num_steps", type=int, default=20)
    p.add_argument("--beta", type=float, default=0.9)
    p.add_argument("--thresh", type=float, default=1.2)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--num_nets", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=1000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--lambda_var", type=float, default=1.0)
    p.add_argument("--lambda_spk", type=float, default=0.0)
    p.add_argument("--spk_floor", type=float, default=0.05)
    p.add_argument("--spk_floor_per_layer", action="store_true")
    p.add_argument("--gamma", type=float, default=0.1)
    p.add_argument("--center_eps", type=float, default=0.05)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--freeze_encoder_epochs", type=int, default=0)
    p.add_argument("--no_ae_init", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--baseline_dir", type=str, default="baseline/snn-ae")
    p.add_argument("--runs_dir", type=str, default=os.path.join(OUT_DIR, "runs"))
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.readout == "spike" and args.dist != "l1":
        raise ValueError("Spike readout requires --dist l1.")

    device = torch.device(args.device)
    input_dim, loaders = build_dataloaders(
        num_events_per_class=args.num_events_per_class,
        batch_size=args.batch_size,
        device=device,
    )
    if input_dim != EXPECTED_INPUT_DIM:
        raise ValueError(
            f"Expected input_dim={EXPECTED_INPUT_DIM} to match baseline/snn-ae weights (24, 19), "
            f"got {input_dim}. Verify drop_angles=True in get_cms_data()."
        )

    suffix = ""
    if args.no_ae_init:
        suffix += "_noinit"
    if args.lambda_spk > 0.0:
        suffix += f"_spk{args.lambda_spk:g}"
        if args.spk_floor_per_layer:
            suffix += "layer"
    run_name = f"dsvdd_{args.readout}_{args.dist}_dz{args.latent_dim}{suffix}"
    run_dir = Path(args.runs_dir) / run_name
    cfg = vars(args) | {"input_dim": input_dim}
    save_run_config(run_dir, cfg)

    reports = []
    for net_idx in range(args.num_nets):
        reports.append(
            train_one_net(
                net_idx=net_idx,
                args=args,
                input_dim=input_dim,
                loaders=loaders,
                run_dir=run_dir,
                device=device,
            )
        )

    summary = {
        "run_name": run_name,
        "input_dim": input_dim,
        "num_nets": args.num_nets,
        "best_mean_roc_aucs": [r["best_mean_roc_auc"] for r in reports],
        "mean_best_roc_auc": float(np.mean([r["best_mean_roc_auc"] for r in reports])),
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore::SyntaxWarning")
    main()