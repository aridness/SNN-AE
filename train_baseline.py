import os
import yaml
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from matplotlib import pyplot as plt

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.default"] = "rm"
plt.rcParams["text.usetex"] = False

from config import OUT_DIR
from snnae import SNNAE, AE
from data_utils import get_cms_data


class GPUBatchLoader:
    def __init__(self, x, y, batch_size=1000, shuffle=True, drop_last=True, device=None):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.x = torch.as_tensor(x, dtype=torch.float32, device=device)
        self.y = torch.as_tensor(y, dtype=torch.float32, device=device)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.n = self.x.shape[0]

    def __iter__(self):
        indices = (
            torch.randperm(self.n, device=self.x.device)
            if self.shuffle
            else torch.arange(self.n, device=self.x.device)
        )
        limit = (self.n // self.batch_size) * self.batch_size if self.drop_last else self.n
        for start in range(0, limit, self.batch_size):
            idx = indices[start : start + self.batch_size]
            yield self.x[idx], self.y[idx]

    def __len__(self):
        if self.drop_last:
            return self.n // self.batch_size
        return (self.n + self.batch_size - 1) // self.batch_size


def build_dataloaders(num_events_per_class=100000, batch_size=1000, device=None):
    data = get_cms_data(
        num_events_per_class=num_events_per_class,
        add_one_hot=False,
        drop_angles=True,
        pt_norm_method="max_per_category",
        pt_offset=0.1,
    )

    loaders = {
        "train": GPUBatchLoader(
            data["sm"],
            np.zeros(len(data["sm"])),
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            device=device,
        ),
        "h0": GPUBatchLoader(
            np.concatenate([data["sm"], data["h0"]], axis=0),
            np.concatenate([np.zeros(len(data["sm"])), np.ones(len(data["h0"]))]),
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            device=device,
        ),
        "hc": GPUBatchLoader(
            np.concatenate([data["sm"], data["hc"]], axis=0),
            np.concatenate([np.zeros(len(data["sm"])), np.ones(len(data["hc"]))]),
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            device=device,
        ),
        "A4l": GPUBatchLoader(
            np.concatenate([data["sm"], data["a4l"]], axis=0),
            np.concatenate([np.zeros(len(data["sm"])), np.ones(len(data["a4l"]))]),
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            device=device,
        ),
        "LQ": GPUBatchLoader(
            np.concatenate([data["sm"], data["lq"]], axis=0),
            np.concatenate([np.zeros(len(data["sm"])), np.ones(len(data["lq"]))]),
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            device=device,
        ),
    }
    return data["sm"].shape[1], loaders


def _save_roc_and_stats(
    run_dir,
    model_label,
    all_tpr,
    all_inv_fpr,
    all_auc,
    all_inv_fpr_at_0_3,
    final_losses,
    all_sparsity=None,
):
    labels = {"A4l": "$A_{4l}$", "h0": "$h_0$", "hc": "$h_+$", "LQ": r"$\phi$"}
    colors = {"A4l": "b", "h0": "r", "hc": "g", "LQ": "m"}

    mean_final_loss = float(np.mean(final_losses))
    std_final_loss = float(np.std(final_losses))

    plt.clf()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_box_aspect(1)
    target_tprs = np.linspace(0, 1, 100)
    auc_mean, auc_std, inv_fpr_at_0_3_mean, inv_fpr_at_0_3_std = {}, {}, {}, {}

    for sig in ["A4l", "h0", "hc", "LQ"]:
        auc_mean[sig] = float(np.mean(all_auc[sig]))
        auc_std[sig] = float(np.std(all_auc[sig]))
        inv_fpr_at_0_3_mean[sig] = float(np.mean(all_inv_fpr_at_0_3[sig]))
        inv_fpr_at_0_3_std[sig] = float(np.std(all_inv_fpr_at_0_3[sig]))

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
        ax.fill_between(
            target_tprs,
            mean_inv_fpr - std_inv_fpr,
            mean_inv_fpr + std_inv_fpr,
            color=colors[sig],
            alpha=0.3,
        )

    ax.plot(
        [1 - i / 10000 for i in range(10000)],
        [1 / (1 - i / 10000) for i in range(10000)],
        color="gray",
        linestyle="--",
    )
    ax.set_yscale("log")
    ax.set_xlabel(r"$\epsilon_s$", fontsize=16)
    ax.set_ylabel(r"$\epsilon_b^{-1}$", fontsize=16)
    ax.set_ylim(1, 1000)
    ax.tick_params(labelsize=14)
    ax.legend(loc="upper right", title=model_label, fontsize=14, title_fontsize=14)
    ax.grid(True)
    fig.savefig(os.path.join(run_dir, "roc.png"), dpi=400, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== {model_label} SUMMARY ({run_dir}) ===")
    with open(os.path.join(run_dir, "stats.txt"), "w") as f:
        for sig in ["A4l", "h0", "hc", "LQ"]:
            line = (
                f"{sig} - AUC: {auc_mean[sig]:.4f} +- {auc_std[sig]:.4f}, "
                f"inv_fpr_0.3: {inv_fpr_at_0_3_mean[sig]:.2f} +- {inv_fpr_at_0_3_std[sig]:.2f}"
            )
            print(line)
            f.write(line + "\n")

        loss_line = f"final loss: {mean_final_loss:.6f} +- {std_final_loss:.6f}"
        print(loss_line)
        f.write("\n" + loss_line + "\n")

        if all_sparsity is not None:
            sparsity_mean = float(np.mean(all_sparsity))
            sparsity_std = float(np.std(all_sparsity))
            sparsity_line = f"sparsity: {sparsity_mean:.4f} +- {sparsity_std:.4f}"
            print(sparsity_line)
            f.write(sparsity_line + "\n")


def _maybe_compile(model):
    try:
        torch._dynamo.config.suppress_errors = True
        return torch.compile(model)
    except Exception:
        return model


def _train_single_snn_worker(net_idx, gpu_id, run_dir, run_args, num_epochs, num_events_per_class, batch_size):
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")

    print(f"-- SNN NET {net_idx} on {device} --", flush=True)
    _, loaders = build_dataloaders(num_events_per_class=num_events_per_class, batch_size=batch_size, device=device)

    raw_net = SNNAE(**run_args)
    net = _maybe_compile(raw_net)
    net.train_model(loaders["train"], num_epochs=num_epochs) # type: ignore
    torch.save(raw_net.state_dict(), os.path.join(run_dir, f"net_{net_idx}_weights.pt"))

    sparsity = float(net.eval_sparsity(loaders["train"])) # type: ignore
    res_tpr, res_inv_fpr, res_auc, res_inv_fpr_0_3 = {}, {}, {}, {}
    for sig in ["A4l", "h0", "hc", "LQ"]:
        tpr, inv_fpr, roc_auc, inv_fpr_at_0_3 = net.eval_model(loaders[sig]) # type: ignore
        res_tpr[sig] = tpr
        res_inv_fpr[sig] = inv_fpr
        res_auc[sig] = roc_auc
        res_inv_fpr_0_3[sig] = inv_fpr_at_0_3

    net.plot_loss_epochs( # type: ignore
        log_yscale=True,
        savefig=os.path.join(run_dir, f"net_{net_idx}_loss_curve.png"),
        show_plots=False,
    )

    num_steps = run_args["num_steps"]
    latent_dim = run_args["latent_dim"]
    lsp_xlabels = [""] * (num_steps * latent_dim)
    for d in range(latent_dim):
        idx = d * num_steps + (num_steps // 4)
        if idx < len(lsp_xlabels):
            lsp_xlabels[idx] = f"$D_{{{d},t}}$"

    net.plot_latent_space_reps([loaders["train"]], ["SM"], xlabels=lsp_xlabels, savefig=os.path.join(run_dir, f"net_{net_idx}_latent_space_reps_sm.png"), show_plots=False) # type: ignore
    net.plot_latent_space_reps([loaders["h0"]], ["$h_0$"], xlabels=lsp_xlabels, savefig=os.path.join(run_dir, f"net_{net_idx}_latent_space_reps_h0.png"), show_plots=False) # type: ignore
    net.plot_latent_space_reps([loaders["hc"]], ["$h_+$"], xlabels=lsp_xlabels, savefig=os.path.join(run_dir, f"net_{net_idx}_latent_space_reps_hc.png"), show_plots=False) # type: ignore
    net.plot_latent_space_reps([loaders["A4l"]], ["$A_{4l}$"], xlabels=lsp_xlabels, savefig=os.path.join(run_dir, f"net_{net_idx}_latent_space_reps_a4l.png"), show_plots=False) # type: ignore
    net.plot_latent_space_reps([loaders["LQ"]], [r"$\phi$"], xlabels=lsp_xlabels, savefig=os.path.join(run_dir, f"net_{net_idx}_latent_space_reps_lq.png"), show_plots=False) # type: ignore

    with open(os.path.join(run_dir, f"net_{net_idx}_losses.txt"), "w") as f:
        f.write(str(net.loss_hist)) # type: ignore

    return net_idx, res_tpr, res_inv_fpr, res_auc, res_inv_fpr_0_3, float(net.loss_hist[-1]), sparsity # type: ignore


def _train_single_ae_worker(net_idx, gpu_id, run_dir, run_args, num_epochs, num_events_per_class, batch_size):
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")

    print(f"-- DNN AE NET {net_idx} on {device} --", flush=True)
    _, loaders = build_dataloaders(num_events_per_class=num_events_per_class, batch_size=batch_size, device=device)

    raw_net = AE(**run_args)
    net = _maybe_compile(raw_net)
    net.train_model(loaders["train"], num_epochs=num_epochs) # type: ignore
    torch.save(raw_net.state_dict(), os.path.join(run_dir, f"net_{net_idx}_weights.pt"))

    res_tpr, res_inv_fpr, res_auc, res_inv_fpr_0_3 = {}, {}, {}, {}
    for sig in ["A4l", "h0", "hc", "LQ"]:
        tpr, inv_fpr, roc_auc, inv_fpr_at_0_3 = net.eval_model(loaders[sig]) # type: ignore
        res_tpr[sig] = tpr
        res_inv_fpr[sig] = inv_fpr
        res_auc[sig] = roc_auc
        res_inv_fpr_0_3[sig] = inv_fpr_at_0_3

    net.plot_loss_epochs( # type: ignore
        log_yscale=True,
        savefig=os.path.join(run_dir, f"net_{net_idx}_loss_curve.png"),
        show_plots=False,
    )

    with open(os.path.join(run_dir, f"net_{net_idx}_losses.txt"), "w") as f:
        f.write(str(net.loss_hist)) # type: ignore

    return net_idx, res_tpr, res_inv_fpr, res_auc, res_inv_fpr_0_3, float(net.loss_hist[-1]), None # type: ignore


def _execute_parallel_runs(worker_fn, run_dir, run_args, num_epochs, num_nets, num_events_per_class, batch_size):
    num_gpus = max(1, torch.cuda.device_count())
    all_tpr = {"A4l": [], "h0": [], "hc": [], "LQ": []}
    all_inv_fpr = {"A4l": [], "h0": [], "hc": [], "LQ": []}
    all_auc = {"A4l": [], "h0": [], "hc": [], "LQ": []}
    all_inv_fpr_at_0_3 = {"A4l": [], "h0": [], "hc": [], "LQ": []}
    final_losses = []
    all_sparsity = []

    if num_gpus > 1 and num_nets > 1:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=num_gpus, mp_context=ctx) as executor:
            futures = [
                executor.submit(
                    worker_fn,
                    i,
                    i % num_gpus,
                    run_dir,
                    run_args,
                    num_epochs,
                    num_events_per_class,
                    batch_size,
                )
                for i in range(num_nets)
            ]
            results = sorted([f.result() for f in futures], key=lambda r: r[0])
    else:
        results = [
            worker_fn(i, 0, run_dir, run_args, num_epochs, num_events_per_class, batch_size)
            for i in range(num_nets)
        ]

    for _, res_tpr, res_inv_fpr, res_auc, res_inv_fpr_0_3, loss_val, sparsity_val in results:
        for sig in ["A4l", "h0", "hc", "LQ"]:
            all_tpr[sig].append(res_tpr[sig])
            all_inv_fpr[sig].append(res_inv_fpr[sig])
            all_auc[sig].append(res_auc[sig])
            all_inv_fpr_at_0_3[sig].append(res_inv_fpr_0_3[sig])
        final_losses.append(loss_val)
        if sparsity_val is not None:
            all_sparsity.append(sparsity_val)

    return all_tpr, all_inv_fpr, all_auc, all_inv_fpr_at_0_3, final_losses, (all_sparsity if all_sparsity else None)


def full_snn_run(
    run_name,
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
    num_events_per_class=100000,
    batch_size=1000,
):
    run_dir = os.path.join(OUT_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)

    save_args = {
        "model": "SNNAE",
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

    run_args = {
        k: save_args[k]
        for k in ["input_dim", "beta", "thresh", "num_steps", "layers", "latent_dim", "lr", "quant", "qpr"]
    }

    all_tpr, all_inv_fpr, all_auc, all_inv_fpr_at_0_3, final_losses, all_sparsity = _execute_parallel_runs(
        _train_single_snn_worker, run_dir, run_args, num_epochs, num_nets, num_events_per_class, batch_size
    )
    _save_roc_and_stats(run_dir, "SNN-AE", all_tpr, all_inv_fpr, all_auc, all_inv_fpr_at_0_3, final_losses, all_sparsity)


def full_ae_run(
    run_name,
    input_dim=19,
    layers=[24, 12],
    latent_dim=4,
    lr=0.001,
    num_epochs=400,
    quant=False,
    qpr=8,
    num_nets=3,
    num_events_per_class=100000,
    batch_size=1000,
):
    run_dir = os.path.join(OUT_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)

    save_args = {
        "model": "AE",
        "input_dim": input_dim,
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

    run_args = {
        k: save_args[k]
        for k in ["input_dim", "layers", "latent_dim", "lr", "quant", "qpr"]
    }

    all_tpr, all_inv_fpr, all_auc, all_inv_fpr_at_0_3, final_losses, _ = _execute_parallel_runs(
        _train_single_ae_worker, run_dir, run_args, num_epochs, num_nets, num_events_per_class, batch_size
    )
    _save_roc_and_stats(run_dir, "DNN-AE", all_tpr, all_inv_fpr, all_auc, all_inv_fpr_at_0_3, final_losses, None)


if __name__ == "__main__":
    full_snn_run(
        run_name="SNNAE-24-12-4-LR001-100k-T20-B09-TH12",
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
        num_events_per_class=100000,
        batch_size=1000,
    )

    full_ae_run(
        run_name="DNNAE-24-12-4-LR001-100k",
        input_dim=19,
        layers=[24, 12],
        latent_dim=4,
        lr=0.001,
        num_epochs=400,
        quant=False,
        qpr=8,
        num_nets=3,
        num_events_per_class=100000,
        batch_size=1000,
    )