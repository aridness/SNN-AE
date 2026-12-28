import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

SIGNAL_KEYS = ("A4l", "h0", "hc", "LQ")
VALID_INV_EB_CAP = 1e6


def run_cmd(cmd: List[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def clean_inv_eb(val: Any, epoch: int, min_epoch: int) -> Optional[float]:
    if epoch < min_epoch or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f <= 0.0 or f >= VALID_INV_EB_CAP:
        return None
    return f


def parse_baseline_stats(path: Path) -> Dict[str, Dict[str, float]]:
    parsed: Dict[str, Dict[str, float]] = {}
    if not path.exists():
        return parsed
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if " - AUC:" not in line:
            continue
        sig, rest = line.split(" - AUC:", 1)
        sig = sig.strip()
        auc_val = float(rest.split("+-")[0].strip())
        inv_val = float(rest.split("inv_fpr_0.3:")[1].split("+-")[0].strip())
        parsed[sig] = {"auc": auc_val, "inv_fpr_0.3": inv_val}
    return parsed


def summarize_run(run_dir: Path, min_epoch: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in sorted(run_dir.glob("metrics_net_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        hist = data.get("history", [])
        if not hist:
            continue

        best_ep = max(hist, key=lambda r: r.get("mean_roc_auc", -1.0))
        last_ep = hist[-1]

        per_sig_auc: Dict[str, Optional[float]] = {}
        per_sig_inv: Dict[str, Optional[float]] = {}
        for k in SIGNAL_KEYS:
            aucs = [r["signals"][k]["roc_auc"] for r in hist if k in r.get("signals", {})]
            invs = [
                clean_inv_eb(r["signals"][k].get("inv_eps_b_at_03"), r.get("epoch", 0), min_epoch)
                for r in hist
                if k in r.get("signals", {})
            ]
            invs_f = [v for v in invs if v is not None]
            per_sig_auc[k] = max(aucs) if aucs else None
            per_sig_inv[k] = max(invs_f) if invs_f else None

        rows.append(
            {
                "run": run_dir.name,
                "net": data.get("net_idx", 0),
                "epochs": len(hist),
                "best_ep": best_ep.get("epoch", -1),
                "best_auc": best_ep.get("mean_roc_auc"),
                "best_1_eb": clean_inv_eb(
                    best_ep.get("mean_inv_eps_b_at_03"), best_ep.get("epoch", 0), min_epoch
                ),
                "best_sic": best_ep.get("mean_max_sic"),
                "last_auc": last_ep.get("mean_roc_auc"),
                "last_1_eb": clean_inv_eb(
                    last_ep.get("mean_inv_eps_b_at_03"), last_ep.get("epoch", 0), min_epoch
                ),
                "spk": last_ep.get("avg_spk_rate"),
                "s1": last_ep.get("spk1_rate"),
                "s2": last_ep.get("spk2_rate"),
                "std": last_ep.get("latent_std_mean"),
                "sig_auc": per_sig_auc,
                "sig_1_eb": per_sig_inv,
            }
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Final SNN-DSVDD vs SNN-AE parity suite.")
    p.add_argument("--repo_dir", type=Path, default=Path("/kaggle/working/SNN-AE"))
    p.add_argument("--runs_dir", type=Path, default=Path("/kaggle/working/results/parity_runs"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2026])
    p.add_argument("--dims", type=int, nargs="+", default=[4, 10, 16])
    p.add_argument("--lambda_spk", type=float, default=0.5)
    p.add_argument("--spk_floor", type=float, default=0.05)
    p.add_argument("--min_epoch", type=int, default=5)
    p.add_argument("--skip_spkfloor", action="store_true")
    p.add_argument("--report_script", type=str, default="eval_report.py")
    p.add_argument("--skip_report", action="store_true")
    args = p.parse_args()

    train_script = args.repo_dir / "train_snndsvdd.py"
    baseline_stats = parse_baseline_stats(args.repo_dir / "baseline/snn-ae/stats.txt")

    experiments: List[tuple[str, List[str]]] = []

    for s in args.seeds:
        name = f"parity_noinit_dz4_s{s}"
        experiments.append(
            (
                name,
                [
                    sys.executable, "-W", "ignore::SyntaxWarning", "-u", str(train_script),
                    "--latent_dim", "4", "--readout", "spike", "--dist", "l1",
                    "--no_ae_init", "--epochs", str(args.epochs), "--num_nets", "1",
                    "--lr", "3e-4", "--weight_decay", "0.0",
                    "--lambda_var", "5.0", "--gamma", "0.2",
                    "--seed", str(s), "--runs_dir", str(args.runs_dir / name),
                ],
            )
        )

    if not args.skip_spkfloor:
        spk_name = "parity_noinit_spkfloor_dz4_s42"
        experiments.append(
            (
                spk_name,
                [
                    sys.executable, "-W", "ignore::SyntaxWarning", "-u", str(train_script),
                    "--latent_dim", "4", "--readout", "spike", "--dist", "l1",
                    "--no_ae_init", "--epochs", str(args.epochs), "--num_nets", "1",
                    "--lr", "3e-4", "--weight_decay", "0.0",
                    "--lambda_var", "5.0", "--gamma", "0.2",
                    "--lambda_spk", str(args.lambda_spk), "--spk_floor", str(args.spk_floor),
                    "--spk_floor_per_layer", "--seed", "42",
                    "--runs_dir", str(args.runs_dir / spk_name),
                ],
            )
        )

    for dz in args.dims:
        if dz == 4:
            continue
        name = f"parity_noinit_dz{dz}_s42"
        experiments.append(
            (
                name,
                [
                    sys.executable, "-W", "ignore::SyntaxWarning", "-u", str(train_script),
                    "--latent_dim", str(dz), "--readout", "spike", "--dist", "l1",
                    "--no_ae_init", "--epochs", str(args.epochs), "--num_nets", "1",
                    "--lr", "3e-4", "--weight_decay", "0.0",
                    "--lambda_var", "5.0", "--gamma", "0.2",
                    "--seed", "42", "--runs_dir", str(args.runs_dir / name),
                ],
            )
        )

    all_rows: List[Dict[str, Any]] = []
    for name, cmd in experiments:
        run_cmd(cmd)
        matches = list((args.runs_dir / name).glob("dsvdd_*"))
        for m in matches:
            all_rows.extend(summarize_run(m, args.min_epoch))

    print("\n=== PARITY SUMMARY (ORACLE PEAK vs FINAL, CLEANED) ===")
    print(
        f"{'run':<34} {'ep':>3} {'peak_auc':>8} {'last_auc':>8} "
        f"{'1/eb':>8} {'sic':>6} {'spk':>6} {'s1/s2':>11} {'std':>6}"
    )
    for r in all_rows:
        inv_str = f"{r['best_1_eb']:.1f}" if r["best_1_eb"] is not None else "masked"
        s1s2 = f"{r['s1']:.3f}/{r['s2']:.3f}"
        print(
            f"{r['run']:<34} {r['best_ep']:>3} {r['best_auc']:>8.4f} {r['last_auc']:>8.4f} "
            f"{inv_str:>8} {r['best_sic']:>6.2f} {r['spk']:>6.4f} {s1s2:>11} {r['std']:>6.3f}"
        )

    if all_rows:
        p_aucs = [r["best_auc"] for r in all_rows if r["best_auc"] is not None]
        l_aucs = [r["last_auc"] for r in all_rows if r["last_auc"] is not None]
        invs = [r["best_1_eb"] for r in all_rows if r["best_1_eb"] is not None]
        inv_summary = f"{np.mean(invs):.1f} +- {np.std(invs):.1f}" if invs else "masked"
        print(
            f"\nAcross runs -> Peak AUC (oracle): {np.mean(p_aucs):.4f} +- {np.std(p_aucs):.4f} "
            f"| Last AUC: {np.mean(l_aucs):.4f} +- {np.std(l_aucs):.4f} "
            f"| 1/eb@0.3 (clean): {inv_summary}"
        )

    if baseline_stats:
        print("\n=== BASELINE SNN-AE REFERENCE ===")
        for sig in SIGNAL_KEYS:
            if sig in baseline_stats:
                b = baseline_stats[sig]
                sig_aucs = [r["sig_auc"].get(sig) for r in all_rows if r["sig_auc"].get(sig) is not None]
                sig_invs = [r["sig_1_eb"].get(sig) for r in all_rows if r["sig_1_eb"].get(sig) is not None]
                best_sig_auc = f"{max(sig_aucs):.4f}" if sig_aucs else "n/a"
                best_sig_inv = f"{max(sig_invs):.1f}" if sig_invs else "masked"
                print(
                    f"{sig:<4} | AE AUC={b['auc']:.4f} (best DSVDD={best_sig_auc}) "
                    f"| AE 1/eb={b['inv_fpr_0.3']:.1f} (best DSVDD={best_sig_inv})"
                )

    report_path = args.repo_dir / args.report_script
    if not args.skip_report and report_path.exists():
        run_cmd(
            [
                sys.executable,
                str(report_path),
                str(args.runs_dir),
                "--baseline_stats",
                str(args.repo_dir / "baseline/snn-ae/stats.txt"),
                "--min_epoch",
                str(args.min_epoch),
            ]
        )


if __name__ == "__main__":
    main()