import os
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader
from matplotlib import pyplot as plt

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.default"] = "rm"
plt.rcParams["text.usetex"] = False

from config import OUT_DIR
from snnae import SNNAE, AE
from data_utils import get_cms_data
from dataset import cdataset


def build_dataloaders(num_events_per_class=100000, batch_size=1000):
    data = get_cms_data(
        num_events_per_class=num_events_per_class,
        add_one_hot=False,
        drop_angles=True,
        pt_norm_method="max_per_category",
        pt_offset=0.1,
    )

    sm_dataset = cdataset(data["sm"], labels=np.zeros(data["sm"].shape[0]))
    h0_dataset = cdataset(
        np.concatenate([data["sm"], data["h0"]], axis=0),
        labels=np.concatenate([np.zeros(data["sm"].shape[0]), np.ones(data["h0"].shape[0])]),
    )
    hc_dataset = cdataset(
        np.concatenate([data["sm"], data["hc"]], axis=0),
        labels=np.concatenate([np.zeros(data["sm"].shape[0]), np.ones(data["hc"].shape[0])]),
    )
    a4l_dataset = cdataset(
        np.concatenate([data["sm"], data["a4l"]], axis=0),
        labels=np.concatenate([np.zeros(data["sm"].shape[0]), np.ones(data["a4l"].shape[0])]),
    )
    lq_dataset = cdataset(
        np.concatenate([data["sm"], data["lq"]], axis=0),
        labels=np.concatenate([np.zeros(data["sm"].shape[0]), np.ones(data["lq"].shape[0])]),
    )

    loaders = {
        "train": DataLoader(sm_dataset, batch_size=batch_size, shuffle=True, drop_last=True),
        "h0": DataLoader(h0_dataset, batch_size=batch_size, shuffle=True, drop_last=True),
        "hc": DataLoader(hc_dataset, batch_size=batch_size, shuffle=True, drop_last=True),
        "A4l": DataLoader(a4l_dataset, batch_size=batch_size, shuffle=True, drop_last=True),
        "LQ": DataLoader(lq_dataset, batch_size=batch_size, shuffle=True, drop_last=True),
    }
    return data["sm"].shape[1], loaders


def full_snn_run(
    run_name,
    loaders,
    input_dim=19,
    beta=0.9,
    thresh=1.2,
    num_steps=20,
    layers=[24, 12],
    latent_dim=4,
    lr=0.001,
    num_epochs=400,
    quant=False,
    qpr=8,
    num_nets=3,
):
    run_dir = os.path.join(OUT_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)

    save_args = {
        "input_dim": input_dim,
        "beta": beta,
        "thresh": thresh,
        "num_steps": num_steps,
        "layers": layers,
        "latent_dim": latent_dim,
        "lr": lr,
        "num_epochs": num_epochs,
        "quant": quant,
        "qpr": qpr,
        "num_nets": num_nets,
    }
    with open(os.path.join(run_dir, "args.yaml"), "w") as f:
        yaml.dump(save_args, f, default_flow_style=False)

    run_args = {k: save_args[k] for k in ["input_dim", "beta", "thresh", "num_steps", "layers", "latent_dim", "lr", "quant", "qpr"]}
    labels = {"A4l": "$A_{4l}$", "h0": "$h_0$", "hc": "$h_+$", "LQ": r"$\phi$"}
    colors = {"A4l": "b", "h0": "r", "hc": "g", "LQ": "m"}

    all_sparsity = []
    all_tpr = {"A4l": [], "h0": [], "hc": [], "LQ": []}
    all_inv_fpr = {"A4l": [], "h0": [], "hc": [], "LQ": []}
    all_auc = {"A4l": [], "h0": [], "hc": [], "LQ": []}
    all_inv_fpr_at_0_3 = {"A4l": [], "h0": [], "hc": [], "LQ": []}
    final_losses = []

    lsp_xlabels = [""] * (num_steps * latent_dim)
    for d in range(latent_dim):
        idx = d * num_steps + (num_steps // 4)
        if idx < len(lsp_xlabels):
            lsp_xlabels[idx] = f"$D_{{{d},t}}$"

    for i in range(num_nets):
        print(f"-- NET {i} --")
        net = SNNAE(**run_args)
        net.train_model(loaders["train"], num_epochs=num_epochs)
        torch.save(net.state_dict(), os.path.join(run_dir, f"net_{i}_weights.pt"))

        all_sparsity.append(net.eval_sparsity(loaders["train"]))
        for sig in ["A4l", "h0", "hc", "LQ"]:
            tpr, inv_fpr, roc_auc, inv_fpr_at_0_3 = net.eval_model(loaders[sig])
            all_tpr[sig].append(tpr)
            all_inv_fpr[sig].append(inv_fpr)
            all_auc[sig].append(roc_auc)
            all_inv_fpr_at_0_3[sig].append(inv_fpr_at_0_3)

        net.plot_loss_epochs(log_yscale=True, savefig=os.path.join(run_dir, f"net_{i}_loss_curve.png"), show_plots=False)
        final_losses.append(net.loss_hist[-1])

        net.plot_latent_space_reps([loaders["train"]], ["SM"], xlabels=lsp_xlabels, savefig=os.path.join(run_dir, f"net_{i}_latent_space_reps_sm.png"), show_plots=False)
        net.plot_latent_space_reps([loaders["h0"]], ["$h_0$"], xlabels=lsp_xlabels, savefig=os.path.join(run_dir, f"net_{i}_latent_space_reps_h0.png"), show_plots=False)
        net.plot_latent_space_reps([loaders["hc"]], ["$h_+$"], xlabels=lsp_xlabels, savefig=os.path.join(run_dir, f"net_{i}_latent_space_reps_hc.png"), show_plots=False)
        net.plot_latent_space_reps([loaders["A4l"]], ["$A_{4l}$"], xlabels=lsp_xlabels, savefig=os.path.join(run_dir, f"net_{i}_latent_space_reps_a4l.png"), show_plots=False)
        net.plot_latent_space_reps([loaders["LQ"]], [r"$\phi$"], xlabels=lsp_xlabels, savefig=os.path.join(run_dir, f"net_{i}_latent_space_reps_lq.png"), show_plots=False)

        with open(os.path.join(run_dir, f"net_{i}_losses.txt"), "w") as f:
            f.write(str(net.loss_hist))

    sparsity_mean, sparsity_std = np.mean(all_sparsity), np.std(all_sparsity)
    mean_final_loss, std_final_loss = np.mean(final_losses), np.std(final_losses)

    plt.clf()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_box_aspect(1)
    target_tprs = np.linspace(0, 1, 100)
    auc_mean, auc_std, inv_fpr_at_0_3_mean, inv_fpr_at_0_3_std = {}, {}, {}, {}

    for sig in ["A4l", "h0", "hc", "LQ"]:
        auc_mean[sig], auc_std[sig] = np.mean(all_auc[sig]), np.std(all_auc[sig])
        inv_fpr_at_0_3_mean[sig], inv_fpr_at_0_3_std[sig] = np.mean(all_inv_fpr_at_0_3[sig]), np.std(all_inv_fpr_at_0_3[sig])
        collected_inv_fprs = []
        for target in target_tprs:
            inv_fprs_at_target = [
                inv_fpr[np.argmin(np.abs(tpr - target))]
                for tpr, inv_fpr in zip(all_tpr[sig], all_inv_fpr[sig])
                if len(tpr) > 0
            ]
            collected_inv_fprs.append(inv_fprs_at_target)
        collected_inv_fprs = np.array(collected_inv_fprs, dtype=float)
        mean_inv_fpr = np.mean(collected_inv_fprs, axis=1)
        std_inv_fpr = np.std(collected_inv_fprs, axis=1)
        ax.plot(target_tprs, mean_inv_fpr, color=colors[sig], lw=2, label=f"{labels[sig]}")
        ax.fill_between(target_tprs, mean_inv_fpr - std_inv_fpr, mean_inv_fpr + std_inv_fpr, color=colors[sig], alpha=0.3)

    ax.plot([1 - i / 10000 for i in range(10000)], [1 / (1 - i / 10000) for i in range(10000)], color="gray", linestyle="--")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\epsilon_s$", fontsize=16)
    ax.set_ylabel(r"$\epsilon_b^{-1}$", fontsize=16)
    ax.set_ylim(1, 1000)
    ax.tick_params(labelsize=14)
    ax.legend(loc="upper right", title="SNN-AE", fontsize=14, title_fontsize=14)
    ax.grid(True)
    fig.savefig(os.path.join(run_dir, "roc.png"), dpi=400, bbox_inches="tight")

    with open(os.path.join(run_dir, "stats.txt"), "w") as f:
        for sig in ["A4l", "h0", "hc", "LQ"]:
            line = f"{sig} - AUC: {auc_mean[sig]:.4f} +- {auc_std[sig]:.4f}, inv_fpr_0.3: {inv_fpr_at_0_3_mean[sig]:.2f} +- {inv_fpr_at_0_3_std[sig]:.2f}"
            print(line)
            f.write(line + "\n")
        f.write(f"\nfinal loss: {mean_final_loss:.6f} +- {std_final_loss:.6f}\n")
        f.write(f"sparsity: {sparsity_mean:.4f} +- {sparsity_std:.4f}\n")


if __name__ == "__main__":
    input_dim, loaders = build_dataloaders(num_events_per_class=100000, batch_size=1000)
    full_snn_run(
        run_name="SNNAE-24-12-4-LR001-100k-T20-B09-TH12",
        loaders=loaders,
        input_dim=input_dim,
        beta=0.9,
        thresh=1.2,
        num_steps=20,
        layers=[24, 12],
        latent_dim=4,
        lr=0.001,
        num_epochs=400,
        quant=False,
        qpr=8,
        num_nets=3,
    )