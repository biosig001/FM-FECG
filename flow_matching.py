from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
from torch import amp
from torch.utils.data import DataLoader
from tqdm import tqdm

import flow_util
from utils.dp_fun import EarlyStopping


@dataclass
class FlowMatchingHP:
    model_name: str = "model"
    epochs: int = 90
    early_stop_patience: int = 5
    batch_size: int = 128
    lr: float = 2e-4
    weight_decay: float = 0.0
    grad_clip: Optional[float] = 1.0
    fp16: bool = False

    # Bridge variance schedule
    sigma_floor: float = 0.0
    sigma_peak: float = 0.5
    sigma_eps: float = 1e-4

    # Time settings
    time_eps: float = 0.03
    time_T: float = 1.0

    # Inference
    inference_steps: int = 1
    sample_k: int = 1

    # Embeddings
    embed_dim: int = 128

    save_file: bool = False


class FlowMatching:
    """Flow-matching baseline for FM-FECG (data-prediction + bridge variance)."""

    def __init__(self, config: Optional[Any] = None, device: Optional[str] = None, hp: Optional[Any] = None) -> None:
        if config is None:
            raise ValueError("FlowMatching baseline requires a global config object")
        self.config = config
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if hp is None:
            self.hp = FlowMatchingHP()
        elif isinstance(hp, dict):
            self.hp = FlowMatchingHP(**hp)
        else:
            self.hp = hp
        self.method_name = "flow"
        self.model: Optional[torch.nn.Module] = None

    # ------------------------ schedule helpers ------------------------
    def _lambda_and_deriv(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = t.view(-1, 1)
        lam = t
        dlam = torch.ones_like(t)
        return lam, dlam

    def _sigma_and_deriv(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Bridge variance: sigma(t) = a + (b-a)*4*t*(1-t)."""
        t = t.view(-1, 1)
        a = self.hp.sigma_floor
        b = self.hp.sigma_peak
        sigma_t = a + (b - a) * (4.0 * t * (1.0 - t))
        ds_dt = (b - a) * 4.0 * (1.0 - 2.0 * t)
        return sigma_t, ds_dt

    def _make_xt(
        self, clean: torch.Tensor, noisy: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lam, dlam = self._lambda_and_deriv(t)
        mu_t = (1.0 - lam) * clean + lam * noisy
        dmu_dt = dlam * (noisy - clean)

        sigma_t, dsigma_dt = self._sigma_and_deriv(t)
        eps = torch.randn_like(clean)
        xt = mu_t + sigma_t * eps
        return xt, eps, mu_t, dmu_dt, (sigma_t, dsigma_dt)

    # ---------------------------------------------------------------------
    # Training
    # ---------------------------------------------------------------------
    def train(self, dataset, val_dataset) -> None:
        torch.backends.cudnn.benchmark = True
        dataloader = DataLoader(
            dataset,
            batch_size=self.hp.batch_size,
            shuffle=True,
            num_workers=0,
            drop_last=False,
        )
        model = flow_util.build_model(self.hp.model_name, self.hp.embed_dim, self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.hp.lr, weight_decay=self.hp.weight_decay)
        use_amp = self.hp.fp16 and self.device.type == "cuda"
        scaler = amp.GradScaler(enabled=use_amp)
        device_type = "cuda" if self.device.type == "cuda" else "cpu"
        autocast_kwargs = dict(device_type=device_type, enabled=use_amp)
        if device_type == "cuda":
            autocast_kwargs["dtype"] = torch.float16

        model.train()
        model_file = self._model_filename()
        early_stopper = EarlyStopping(patience=self.hp.early_stop_patience)

        for epoch in range(self.hp.epochs):
            epoch_loss = 0.0
            step_count = 0
            progress = tqdm(
                dataloader,
                desc=f"Flow Epoch {epoch}, loss: {0:.4f}",
                disable=False,
                dynamic_ncols=True,
            )
            for noisy_sig, clean_sig in progress:
                noisy = noisy_sig.squeeze(dim=1).to(self.device, dtype=torch.float32)
                clean = clean_sig.squeeze(dim=1).to(self.device, dtype=torch.float32)
                batch = noisy.shape[0]
                optimizer.zero_grad(set_to_none=True)

                with amp.autocast(**autocast_kwargs):
                    t = torch.rand(batch, device=self.device)
                    t = t * (self.hp.time_T - self.hp.time_eps) + self.hp.time_eps
                    xt, eps, mu_t, dmu_dt, (sigma_t, dsigma_dt) = self._make_xt(clean, noisy, t)
                    pred_x0 = model(xt, noisy, t).squeeze(1)
                    loss = F.mse_loss(pred_x0, clean)

                scaler.scale(loss).backward()
                if self.hp.grad_clip is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.hp.grad_clip)
                scaler.step(optimizer)
                scaler.update()

                epoch_loss += loss.detach().item()
                step_count += 1
                running = epoch_loss / step_count
                progress.set_description(f"Flow Epoch {epoch}, loss: {running:.4f}")

            avg_loss = epoch_loss / max(step_count, 1)
            stop, improved = early_stopper.step(avg_loss)
            if improved:
                flow_util.save_checkpoint(self.config, self.hp, model, optimizer, scaler, model_file)
            if stop:
                print(f"Early stopping at epoch {epoch} with loss {avg_loss:.4f}")
                break
            torch.cuda.empty_cache()

        self.model = model

    # ---------------------------------------------------------------------
    # Evaluation / inference
    # ---------------------------------------------------------------------
    def test(self, dataset) -> Dict[str, float]:
        model_file = self._model_filename()
        model = flow_util.load_model(self.config, self.hp, self.device, model_file)
        model.eval()

        def sample_batch_fn(noisy: torch.Tensor) -> torch.Tensor:
            return self._sample_flow(model, noisy)

        results = flow_util.run_test_pipeline(
            config=self.config,
            hp=self.hp,
            device=self.device,
            dataset=dataset,
            batch_size=self.hp.batch_size,
            seg_len=self.config.seg_len,
            sample_batch_fn=sample_batch_fn,
            method_name=self.method_name,
        )
        return results

    # ------------------------------ helpers ------------------------------
    def get_params(self) -> FlowMatchingHP:
        return self.hp

    def _model_filename(self) -> str:
        return f"{self.config.db}_{self.hp.model_name}_{self.config.test_idx}_flow_{self.config.seg_len}"

    def _sample_flow(self, model: torch.nn.Module, noisy: torch.Tensor) -> torch.Tensor:
        sample_total = None
        for _ in range(self.hp.sample_k):
            preds = self._euler_solver(model, noisy)
            if sample_total is None:
                sample_total = preds
            else:
                sample_total = sample_total + preds
        return sample_total / float(self.hp.sample_k)

    def _euler_solver(self, model: torch.nn.Module, noisy: torch.Tensor) -> torch.Tensor:
        steps = max(self.hp.inference_steps, 1)
        timesteps = torch.linspace(self.hp.time_T, self.hp.time_eps, steps, device=noisy.device)
        sigma_T, _ = self._sigma_and_deriv(torch.tensor([self.hp.time_T], device=noisy.device))
        sigma_T = sigma_T.view(1, 1)
        xt = noisy + sigma_T * torch.randn_like(noisy)

        for idx in range(len(timesteps) - 1):
            t_cur = timesteps[idx]
            t_next = timesteps[idx + 1]
            dt = t_next - t_cur
            vec_t = torch.ones(noisy.shape[0], device=noisy.device) * t_cur
            x0_hat = model(xt, noisy, vec_t).squeeze(1)
            lam, dlam = self._lambda_and_deriv(vec_t)
            mu_t = (1.0 - lam) * x0_hat + lam * noisy
            mu_t_prime = dlam * (noisy - x0_hat)
            sigma_t, dsigma_dt = self._sigma_and_deriv(vec_t)
            sigma_safe = torch.clamp(sigma_t, min=self.hp.sigma_eps)
            u = mu_t_prime + (dsigma_dt / sigma_safe) * (xt - mu_t)
            xt = xt + dt * u

        t_last = timesteps[-1]
        vec_t = torch.ones(noisy.shape[0], device=noisy.device) * t_last
        x0_hat = model(xt, noisy, vec_t).squeeze(1)
        lam, dlam = self._lambda_and_deriv(vec_t)
        mu_t = (1.0 - lam) * x0_hat + lam * noisy
        mu_t_prime = dlam * (noisy - x0_hat)
        sigma_t, dsigma_dt = self._sigma_and_deriv(vec_t)
        sigma_safe = torch.clamp(sigma_t, min=self.hp.sigma_eps)
        u = mu_t_prime + (dsigma_dt / sigma_safe) * (xt - mu_t)
        dt = -t_last
        xt = xt + dt * u
        return xt
