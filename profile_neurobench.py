import os
import json
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from neurobench.models import SNNTorchModel, TorchModel
from neurobench.benchmarks import Benchmark
from neurobench.metrics.static import Footprint, ConnectionSparsity
from neurobench.metrics.workload import ActivationSparsity, SynapticOperations

from snnae import SNNAE, AE
from dataset import cdataset
from data_utils import get_cms_data


class NeuroBenchSNNAEWrapper(nn.Module):
    """Ensures device alignment and adds a dummy time axis for NeuroBench's custom_forward=True."""
    def __init__(self, model: SNNAE):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.model.device)
        return self.model(x).unsqueeze(0)


class NeuroBenchDNNAEWrapper(nn.Module):
    """Ensures device alignment for standard ANN evaluation in NeuroBench."""
    def __init__(self, model: AE):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.model.device)
        return self.model(x)


def build_sm_dataloader(num_events=100000, batch_size=1000):
    data = get_cms_data(
        num_events_per_class=num_events,
        add_one_hot=False,
        drop_angles=True,
        pt_norm_method="max_per_category",
        pt_offset=0.1,
    )
    sm_dataset = cdataset(data["sm"], np.zeros(len(data["sm"])))
    return DataLoader(sm_dataset, batch_size=batch_size, shuffle=False)


def summarize_metrics(runs):
    summary = {}
    for key in ["Footprint", "ConnectionSparsity", "ActivationSparsity"]:
        vals = [r[key] for r in runs if key in r]
        if vals:
            summary[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    if "SynapticOperations" in runs[0]:
        summary["SynapticOperations"] = {}
        for subkey in runs[0]["SynapticOperations"]:
            vals = [r["SynapticOperations"][subkey] for r in runs]
            summary["SynapticOperations"][subkey] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
            }
    return summary


def profile_directory(baseline_dir, test_loader, is_snn=True):
    args_path = os.path.join(baseline_dir, "args.yaml")
    if not os.path.exists(args_path):
        print(f"Skipping {baseline_dir} (args.yaml not found)")
        return

    with open(args_path, "r") as f:
        args = yaml.safe_load(f)

    num_nets = args.get("num_nets", 3)
    per_run_results = []

    static_metrics = [Footprint, ConnectionSparsity]
    workload_metrics = [ActivationSparsity, SynapticOperations]

    for idx in range(num_nets):
        ckpt_path = os.path.join(baseline_dir, f"net_{idx}_weights.pt")
        if is_snn:
            net = SNNAE(
                input_dim=args["input_dim"],
                beta=args["beta"],
                thresh=args["thresh"],
                num_steps=args["num_steps"],
                layers=args["layers"],
                latent_dim=args["latent_dim"],
                lr=args["lr"],
                quant=args.get("quant", False),
                qpr=args.get("qpr", 8),
            )
            net.load_state_dict(torch.load(ckpt_path, map_location=net.device))
            net.eval()
            nb_model = SNNTorchModel(NeuroBenchSNNAEWrapper(net), custom_forward=True)
        else:
            net = AE(
                input_dim=args["input_dim"],
                layers=args["layers"],
                latent_dim=args["latent_dim"],
                lr=args["lr"],
                quant=args.get("quant", False),
                qpr=args.get("qpr", 8),
            )
            net.load_state_dict(torch.load(ckpt_path, map_location=net.device))
            net.eval()
            nb_model = TorchModel(NeuroBenchDNNAEWrapper(net))

        benchmark = Benchmark(
            nb_model,
            test_loader,
            preprocessors=[],
            postprocessors=[],
            metrics=[static_metrics, workload_metrics], # type: ignore
        ) # type: ignore
        metrics = benchmark.run()
        per_run_results.append(metrics)
        print(f"[{baseline_dir}] Run {idx}: {metrics}")

    output = {
        "summary": summarize_metrics(per_run_results),
        "runs": per_run_results,
    }
    out_path = os.path.join(baseline_dir, "neurobench_stats.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved NeuroBench summary to {out_path}\n")


if __name__ == "__main__":
    sm_loader = build_sm_dataloader(num_events=100000, batch_size=1000)
    profile_directory("baseline/snn-ae", sm_loader, is_snn=True)
    profile_directory("baseline/dnn-ae", sm_loader, is_snn=False)