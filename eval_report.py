import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

SIGNAL_KEYS = ("A4l", "h0", "hc", "LQ")
DILLON_TO_LOCAL = {"A4l": "A4l", "h0": "h0", "h+": "hc", "phi": "LQ"}

# Dillon et al. (2026), Table 1 (5-run mean +- std, SNN-AE reference)
DILLON_TABLE1_SNN_AE = {
    "A4l": {"auc": 0.880, "auc_std": 0.006, "inv_eb": 217.3, "inv_eb_std": 29.6},
    "h0":  {"auc": 0.719, "auc_std": 0.014, "inv_eb": 19.0,  "inv_eb_std": 1.0},
    "hc":  {"auc": 0.899, "auc_std": 0.006, "inv_eb": 71.3,  "inv_eb_std": 2.8},
    "LQ":  {"auc": 0.802, "auc_std": 0.011, "inv_eb": 25.7,  "inv_eb_std": 0.9},
}

VALID_INV_EB_CAP = 1e6


def clean_inv_eb(val: Any, epoch: int, min_epoch: int = 5) -> Optional[float]:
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
    out: Dict[str, Dict[str, float]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if " - AUC:" not in line:
            continue
        sig, rest = line.split(" - AUC:", 1)
        sig = sig.strip()
        auc_mean = float(rest.split("+-")[0].strip())
        inv_part = rest.split("inv_fpr_0.3:")[1]
        inv_mean = float(inv_part.split("+-")[0].strip())
        out[sig] = {"auc": auc_mean, "inv_eb": inv_mean}
    return out


def discover_run_dirs(roots: List[Path]) -> List[Path]:
    found: List[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if list(root.glob("metrics_net_*.json")):
            found.append(root)
        for p in sorted(root.rglob("metrics_net_*.json")):
            if p.parent not in found:
                found.append(p.parent)
    return found


def mean_std(vals: List[Optional[float]]) -> Dict[str, Optional[float]]:
    arr = np.array([v for v in vals if v is not None], dtype=float)
    if arr.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
    }


def extract_records(run_dir: Path, min_epoch: int) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    for path in sorted(run_dir.glob("metrics_net_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        hist = data.get("history", [])
        if not hist:
            continue

        best_row = max(hist, key=lambda r: r.get("mean_roc_auc", -1.0))
        last_row = hist[-1]

        def sig_summary(row: Dict[str, Any], use_best_over_hist: bool = False) -> Dict[str, Dict[str, Optional[float]]]:
            sigs = row.get("signals", {})
            summary: Dict[str, Dict[str, Optional[float]]] = {}
            for k in SIGNAL_KEYS:
                if use_best_over_hist:
                    aucs = [h["signals"][k]["roc_auc"] for h in hist if k in h.get("signals", {})]
                    invs = [
                        clean_inv_eb(h["signals"][k].get("inv_eps_b_at_03"), h.get("epoch", 0), min_epoch)
                        for h in hist
                        if k in h.get("signals", {})
                    ]
                    invs_f = [v for v in invs if v is not None]
                    summary[k] = {
                        "auc": max(aucs) if aucs else None,
                        "inv_eb": max(invs_f) if invs_f else None,
                    }
                else:
                    s = sigs.get(k, {})
                    summary[k] = {
                        "auc": s.get("roc_auc"),
                        "inv_eb": clean_inv_eb(s.get("inv_eps_b_at_03"), row.get("epoch", 0), min_epoch),
                    }
            return summary

        recs.append(
            {
                "run": run_dir.name,
                "net": data.get("net_idx", 0),
                "epochs": len(hist),
                "peak_epoch_oracle": best_row.get("epoch"),
                "peak_auc_oracle": best_row.get("mean_roc_auc"),
                "peak_inv_eb_clean": clean_inv_eb(
                    best_row.get("mean_inv_eps_b_at_03"), best_row.get("epoch", 0), min_epoch
                ),
                "peak_sic": best_row.get("mean_max_sic"),
                "last_auc": last_row.get("mean_roc_auc"),
                "last_inv_eb_clean": clean_inv_eb(
                    last_row.get("mean_inv_eps_b_at_03"), last_row.get("epoch", 0), min_epoch
                ),
                "last_loss": last_row.get("loss"),
                "last_spk": last_row.get("avg_spk_rate"),
                "last_s1": last_row.get("spk1_rate"),
                "last_s2": last_row.get("spk2_rate"),
                "last_std": last_row.get("latent_std_mean"),
                "peak_signals_oracle": sig_summary(best_row, use_best_over_hist=True),
                "last_signals": sig_summary(last_row, use_best_over_hist=False),
            }
        )
    return recs


def fmt_ms(d: Dict[str, Optional[float]], fmt: str = ".4f") -> str:
    if d["mean"] is None:
        return "n/a"
    if d["n"] <= 1: # type: ignore
        return f"{d['mean']:{fmt}}"
    return f"{d['mean']:{fmt}}+-{d['std']:{fmt}}"


def main() -> None:
    p = argparse.ArgumentParser(description="Dillon-aligned clean evaluation report.")
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--baseline_stats", type=Path, default=Path("baseline/snn-ae/stats.txt"))
    p.add_argument("--min_epoch", type=int, default=5)
    p.add_argument("--out_json", type=Path, default=Path("/kaggle/working/results/clean_eval_report.json"))
    p.add_argument("--out_md", type=Path, default=Path("/kaggle/working/results/clean_eval_report.md"))
    args = p.parse_args()

    run_dirs = discover_run_dirs(args.roots)
    records: List[Dict[str, Any]] = []
    for rd in run_dirs:
        records.extend(extract_records(rd, args.min_epoch))

    baseline = parse_baseline_stats(args.baseline_stats)

    lines: List[str] = []
    lines.append("# Clean Evaluation Report (Oracle Peak vs. Final Epoch)")
    lines.append(
        f"- Caveat: `peak_*` uses post-hoc/oracle max over logged epochs (no held-out val checkpointing). "
        f"`1/eb@0.3` masked for `epoch < {args.min_epoch}`, non-finite, `<= 0`, or `>= {VALID_INV_EB_CAP:.0e}`."
    )
    lines.append("")
    lines.append("| Run | Net | Ep | Peak Ep | Peak AUC (oracle) | Last AUC | Peak 1/eb (clean) | Last 1/eb (clean) | Last spk (s1/s2) | Last std |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for r in records:
        p_inv = f"{r['peak_inv_eb_clean']:.1f}" if r["peak_inv_eb_clean"] is not None else "masked"
        l_inv = f"{r['last_inv_eb_clean']:.1f}" if r["last_inv_eb_clean"] is not None else "masked"
        spk_str = (
            f"{r['last_spk']:.4f} ({r['last_s1']:.3f}/{r['last_s2']:.3f})"
            if r["last_spk"] is not None and r["last_s1"] is not None and r["last_s2"] is not None
            else "n/a"
        )
        lines.append(
            f"| {r['run']} | {r['net']} | {r['epochs']} | {r['peak_epoch_oracle']} | "
            f"{r['peak_auc_oracle']:.4f} | {r['last_auc']:.4f} | {p_inv} | {l_inv} | {spk_str} | "
            f"{r['last_std']:.3f} |"
        )

    agg = {
        "peak_auc_oracle": mean_std([r["peak_auc_oracle"] for r in records]),
        "last_auc": mean_std([r["last_auc"] for r in records]),
        "peak_inv_eb_clean": mean_std([r["peak_inv_eb_clean"] for r in records]),
        "last_inv_eb_clean": mean_std([r["last_inv_eb_clean"] for r in records]),
        "last_spk": mean_std([r["last_spk"] for r in records]),
    }

    lines.append("")
    lines.append("## Aggregate Across Runs")
    lines.append(f"- Peak AUC (oracle): {fmt_ms(agg['peak_auc_oracle'])}")
    lines.append(f"- Last AUC: {fmt_ms(agg['last_auc'])}")
    lines.append(f"- Peak 1/eb@0.3 (clean): {fmt_ms(agg['peak_inv_eb_clean'], '.1f')}")
    lines.append(f"- Last 1/eb@0.3 (clean): {fmt_ms(agg['last_inv_eb_clean'], '.1f')}")
    lines.append(f"- Final spike rate: {fmt_ms(agg['last_spk'])}")

    lines.append("")
    lines.append("## Per-Signal Reference Comparison (Repo Baseline & Dillon 2026 Table 1)")
    lines.append("| Signal | Repo AE AUC | Repo AE 1/eb | Dillon SNN-AE AUC | Dillon SNN-AE 1/eb | DSVDD Peak AUC (oracle) | DSVDD Peak 1/eb (clean) | DSVDD Last AUC |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

    per_sig_out: Dict[str, Any] = {}
    for sig in SIGNAL_KEYS:
        d_auc = mean_std([r["peak_signals_oracle"][sig]["auc"] for r in records])
        d_inv = mean_std([r["peak_signals_oracle"][sig]["inv_eb"] for r in records])
        d_last_auc = mean_std([r["last_signals"][sig]["auc"] for r in records])
        per_sig_out[sig] = {"peak_auc": d_auc, "peak_inv_eb": d_inv, "last_auc": d_last_auc}

        repo_b = baseline.get(sig, {})
        dil = DILLON_TABLE1_SNN_AE[sig]
        lines.append(
            f"| {sig} | "
            f"{repo_b['auc']:.4f}" if "auc" in repo_b else f"| {sig} | n/a",
        )
        # Format cleanly in one row
        lines[-1] = (
            f"| {sig} | "
            f"{repo_b.get('auc', float('nan')):.4f} | "
            f"{repo_b.get('inv_eb', float('nan')):.1f} | "
            f"{dil['auc']:.3f}+-{dil['auc_std']:.3f} | "
            f"{dil['inv_eb']:.1f}+-{dil['inv_eb_std']:.1f} | "
            f"{fmt_ms(d_auc)} | "
            f"{fmt_ms(d_inv, '.1f')} | "
            f"{fmt_ms(d_last_auc)} |"
        )

    md_text = "\n".join(lines) + "\n"
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md_text, encoding="utf-8")
    args.out_json.write_text(
        json.dumps(
            {
                "n_runs_found": len(run_dirs),
                "records": records,
                "aggregate": agg,
                "per_signal": per_sig_out,
                "dillon_table1_ref": DILLON_TABLE1_SNN_AE,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(md_text)
    print(f"Saved: {args.out_md} and {args.out_json}")


if __name__ == "__main__":
    main()