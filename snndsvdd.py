from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple
import torch
import torch.nn as nn
import snntorch as snn

try:
    from hls4ml.contrib.snntorch import SNNReadout  # type: ignore
except ImportError:
    class SNNReadout(nn.Identity):
        def __init__(
            self,
            n_classes: int,
            window_size: int = 20,
            output_mode: str = "spike",
            beta: float = 1.0,
            **kwargs: Any,
        ) -> None:
            super().__init__()
            self.n_classes = n_classes
            self.window_size = window_size
            self.output_mode = output_mode
            self.beta = beta


class SNNDSVDD(nn.Module):
    def __init__(
        self,
        input_dim: int = 19,
        hidden_dims: tuple = (24, 12),
        latent_dim: int = 4,
        num_steps: int = 20,
        beta: float = 0.9,
        thresh: float = 1.2,
        readout_mode: str = "membrane",
        dist_metric: str = "l2",
    ) -> None:
        super().__init__()
        if readout_mode not in ("membrane", "spike"):
            raise ValueError(f"Unsupported readout_mode: {readout_mode}")
        if dist_metric not in ("l1", "l2"):
            raise ValueError(f"Unsupported dist_metric: {dist_metric}")
        if readout_mode == "spike" and dist_metric != "l1":
            raise ValueError("Spike-count readout is configured for L1 distance.")

        self.latent_dim = latent_dim
        self.num_steps = num_steps
        self.beta = beta
        self.thresh = thresh
        self.readout_mode = readout_mode
        self.dist_metric = dist_metric
        h1, h2 = hidden_dims

        # indices match the snn architecture
        layers = [
            nn.Linear(input_dim, h1, bias=False),  # removing bias to avoid constant-shift solution (W = 0, b = c)
            snn.Leaky(beta=beta, threshold=thresh),
            nn.Linear(h1, h2, bias=False),
            snn.Leaky(beta=beta, threshold=thresh),
            nn.Linear(h2, latent_dim, bias=False),
        ]
        # adding a final spiking layer if we are using as readout the firing rate
        if readout_mode == "spike":
            layers.append(snn.Leaky(beta=beta, threshold=thresh))

        self.encoder_layers = nn.ModuleList(layers)
        self.readout = SNNReadout(
            n_classes=latent_dim,
            window_size=num_steps,
            output_mode=readout_mode,
            beta=beta if readout_mode == "membrane" else 1.0,  # beta is 1 to avoid decay since we need to average firing rate
        )

        # Registered as a buffer so c moves with .to(device) and saves in state_dict
        self.register_buffer("center", torch.zeros(latent_dim))

    def forward_with_rates(self, x: torch.Tensor) -> tuple:
        cur_encode_0 = self.encoder_layers[0](x)

        # initialize hidden LIF
        mem1 = self.encoder_layers[1].init_leaky()  # type: ignore
        mem2 = self.encoder_layers[3].init_leaky()  # type: ignore

        # final readout state
        out = None
        mem3 = self.encoder_layers[5].init_leaky() if self.readout_mode == "spike" else None  # type: ignore

        # tracking hidden firing rates for collapse diagnostics
        spk1_sum = 0.0
        spk2_sum = 0.0

        for _ in range(self.num_steps):
            spk1, mem1 = self.encoder_layers[1](cur_encode_0, mem1)
            cur2 = self.encoder_layers[2](spk1)
            spk2, mem2 = self.encoder_layers[3](cur2, mem2)
            cur3 = self.encoder_layers[4](spk2)

            spk1_sum = spk1_sum + spk1.detach().mean()
            spk2_sum = spk2_sum + spk2.detach().mean()

            # update out for membrane and spike
            if self.readout_mode == "membrane":
                # Final-step membrane potential u_T(x) after the last Linear layer
                out = cur3
            else:
                spk3, mem3 = self.encoder_layers[5](cur3, mem3)
                out = spk3 if out is None else out + spk3

        z = out if self.readout_mode == "membrane" else out / self.num_steps # type: ignore

        spk1_rate = spk1_sum / float(self.num_steps)
        spk2_rate = spk2_sum / float(self.num_steps)
        avg_spk_rate = 0.5 * (spk1_rate + spk2_rate)
        return z, avg_spk_rate, spk1_rate, spk2_rate

    def forward(self, x: torch.Tensor) -> tuple:
        z, avg_spk_rate, _, _ = self.forward_with_rates(x)
        return z, avg_spk_rate

    def anomaly_score(self, z: torch.Tensor) -> torch.Tensor:
        diff = z - self.center.unsqueeze(0)  # type: ignore
        if self.dist_metric == "l2":
            return (diff ** 2).sum(dim=-1)
        return diff.abs().sum(dim=-1)

    '''
    def forward(self, x: torch.Tensor) -> tuple:
        cur_encode_0 = self.encoder_layers[0](x)

        # initialize hidden LIF
        mem1 = self.encoder_layers[1].init_leaky()  # type: ignore
        mem2 = self.encoder_layers[3].init_leaky()  # type: ignore

        # final readout state
        out = None
        mem3 = self.encoder_layers[5].init_leaky() if self.readout_mode == "spike" else None  # type: ignore

        # tracking hidden firing rates for collapse diagnostics
        spk1_sum = 0.0
        spk2_sum = 0.0

        for _ in range(self.num_steps):
            spk1, mem1 = self.encoder_layers[1](cur_encode_0, mem1)
            cur2 = self.encoder_layers[2](spk1)
            spk2, mem2 = self.encoder_layers[3](cur2, mem2)
            cur3 = self.encoder_layers[4](spk2)

            spk1_sum = spk1_sum + spk1.detach().mean()
            spk2_sum = spk2_sum + spk2.detach().mean()

            # update out for membrane and spike
            if self.readout_mode == "membrane":
                # Final-step membrane potential u_T(x) after the last Linear layer
                out = cur3
            else:
                spk3, mem3 = self.encoder_layers[5](cur3, mem3)
                out = spk3 if out is None else out + spk3

        z = out if self.readout_mode == "membrane" else out / self.num_steps # type: ignore

        avg_spk_rate = (spk1_sum + spk2_sum) / (2.0 * self.num_steps)
        return z, avg_spk_rate

    def anomaly_score(self, z: torch.Tensor) -> torch.Tensor:
        diff = z - self.center.unsqueeze(0) # type: ignore
        if self.dist_metric == "l2":
            return (diff ** 2).sum(dim=-1)
        return diff.abs().sum(dim=-1)
    '''

    @torch.no_grad()
    def init_center_from_loader(
        self,
        loader: Iterable[Any],
        device: torch.device,
        eps: float = 0.05,
        max_batches: Optional[int] = None,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()

        total_z = torch.zeros(self.latent_dim, device=device, dtype=torch.float32)
        total_count = 0

        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            x = x.to(device=device, dtype=torch.float32, non_blocking=True)
            z, _ = self.forward(x)
            total_z += z.float().sum(dim=0)
            total_count += x.shape[0]

        if total_count == 0:
            raise RuntimeError("Empty loader when initializing Deep SVDD center c.")

        c = total_z / float(total_count)
        # Clamp near-zero coordinates away from 0 to prevent trivial c = 0 collapse
        small_mask = c.abs() < eps
        c = torch.where(
            small_mask,
            torch.where(c >= 0, torch.full_like(c, eps), torch.full_like(c, -eps)),
            c,
        )
        self.center.copy_(c.to(self.center.dtype)) # type: ignore

        if was_training:
            self.train()
        return self.center # type: ignore

    @torch.no_grad()
    def load_ae_encoder_weights(
        self,
        checkpoint_path: Path,
        scale_final_to_thresh: float = 0.8,
        map_location: str = "cpu",
    ) -> Dict[str, Any]:
        ckpt = torch.load(checkpoint_path, map_location=map_location)
        state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

        loaded_layers = []
        for idx in (0, 2):
            key = f"encoder_layers.{idx}.weight"
            if key in state_dict and state_dict[key].shape == self.encoder_layers[idx].weight.shape:
                self.encoder_layers[idx].weight.copy_(state_dict[key]) # type: ignore
                loaded_layers.append(idx)

        key4 = "encoder_layers.4.weight"
        target4 = self.encoder_layers[4].weight
        if key4 in state_dict and state_dict[key4].shape == target4.shape:
            target4.copy_(state_dict[key4]) # type: ignore
            loaded_layers.append(4)
        else:
            # For Dz != 4 (e.g., 10, 16), rescale init so initial currents reach ~0.8 * thresh
            nn.init.kaiming_uniform_(target4, a=0.0, nonlinearity="linear") # type: ignore
            current_scale = target4.abs().mean().clamp_min(1e-6) # type: ignore
            target4.mul_((scale_final_to_thresh * self.thresh) / current_scale) # type: ignore
            loaded_layers.append("4_rescaled")

        return {"checkpoint": str(checkpoint_path), "loaded": loaded_layers}


def dsvdd_loss(
    z: torch.Tensor,
    center: torch.Tensor,
    dist_metric: str = "l2",
    lambda_var: float = 1.0,
    gamma: float = 0.1,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    diff = z - center.unsqueeze(0)
    if dist_metric == "l2":
        scores = (diff ** 2).sum(dim=-1)
    elif dist_metric == "l1":
        scores = diff.abs().sum(dim=-1)
    else:
        raise ValueError(f"Unsupported dist_metric: {dist_metric}")

    data_loss = scores.mean()

    if z.shape[0] > 1:
        std_per_dim = z.std(dim=0, unbiased=False)
        var_penalty = torch.clamp(gamma - std_per_dim, min=0.0).sum()
        mean_std = float(std_per_dim.mean().detach().item())
    else:
        var_penalty = torch.zeros((), device=z.device, dtype=z.dtype)
        mean_std = 0.0

    total_loss = data_loss + lambda_var * var_penalty
    metrics = {
        "loss_total": float(total_loss.detach().item()),
        "loss_data": float(data_loss.detach().item()),
        "loss_var_floor": float(var_penalty.detach().item()),
        "latent_std_mean": mean_std,
        "score_mean": float(scores.detach().mean().item()),
    }
    return total_loss, metrics

def spk_floor_loss(
    spk1_rate: torch.Tensor,
    spk2_rate: torch.Tensor,
    min_rate: float = 0.05,
    per_layer: bool = True,
) -> torch.Tensor:
    """Training-only hinge penalty to prevent silent hidden-LIF collapse."""
    floor = torch.as_tensor(min_rate, device=spk1_rate.device, dtype=spk1_rate.dtype)
    if per_layer:
        return torch.relu(floor - spk1_rate) + torch.relu(floor - spk2_rate)
    avg_rate = 0.5 * (spk1_rate + spk2_rate)
    return torch.relu(floor - avg_rate)