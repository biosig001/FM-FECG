from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, Callable, Dict

import numpy as np
import torch
from torch import amp
from torch.utils.data import DataLoader

from model import ConditionalModel
import utils.data_util as du
import utils.file_util as fu
import utils.util as util


def build_model(model_name: str, embed_dim: int, device: torch.device) -> torch.nn.Module:
   
    model = ConditionalModel(feats=128)

    return model.to(device)


def save_checkpoint(
    config: Any,
    hp: Any,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: amp.GradScaler,
    model_file: str,
) -> None:
    path = f"{config.model_file}/{model_file}.pt"
    if is_dataclass(hp):
        hp_state = asdict(hp)
    elif isinstance(hp, dict):
        hp_state = hp
    elif hasattr(hp, "__dict__"):
        hp_state = vars(hp)
    else:
        hp_state = {}
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "hp": hp_state,
    }
    torch.save(state, path)


def load_model(config: Any, hp: Any, device: torch.device, model_file: str) -> torch.nn.Module:
    path = f"{config.model_file}/{model_file}.pt"
    checkpoint = torch.load(path, map_location=device)
    model = build_model(hp.model_name, hp.embed_dim, device)
    model.load_state_dict(checkpoint["model"])
    return model


def run_test_pipeline(
    config: Any,
    hp: Any,
    device: torch.device,
    dataset: Any,
    batch_size: int,
    seg_len: int,
    sample_batch_fn: Callable[[torch.Tensor], torch.Tensor],
    method_name: str = "flow",
) -> Dict[str, float]:
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    ori_fecg = None
    pre_fecg = None
    aecg = None
    with torch.no_grad():
        for noisy_sig, clean_sig in dataloader:
            noisy = noisy_sig.squeeze(dim=1).to(device, dtype=torch.float32)
            clean = clean_sig.squeeze(dim=1).to(device, dtype=torch.float32)
            preds, _ = util.timed_call(sample_batch_fn, noisy, sync_cuda=True, cuda_device=device)
            if isinstance(preds, tuple):
                preds = preds[0]

            if ori_fecg is None:
                ori_fecg = clean.detach().cpu().numpy().flatten()
                pre_fecg = preds.detach().cpu().numpy().flatten()
                aecg = noisy.detach().cpu().numpy().flatten()
            else:
                ori_fecg = np.hstack((ori_fecg, clean.detach().cpu().numpy().flatten()))
                pre_fecg = np.hstack((pre_fecg, preds.detach().cpu().numpy().flatten()))
                aecg = np.hstack((aecg, noisy.detach().cpu().numpy().flatten()))

    pre_fecg = pre_fecg.reshape((len(pre_fecg) // seg_len, 1, seg_len))
    pre_fecg = du.deframe(pre_fecg)
    ori_fecg = ori_fecg.reshape((len(ori_fecg) // seg_len, 1, seg_len))
    ori_fecg = du.deframe(ori_fecg)
    aecg = aecg.reshape((len(aecg) // seg_len, 1, seg_len))
    aecg = du.deframe(aecg)

    fqrs_rpeaks = dataset.get_fqrs()
    record_len = dataset.get_record_len()

    pre_fecg = du.butter_bandpass_filter(pre_fecg, config.filter[0], config.filter[1], config.fs, axis=0)
    ori_fecg = du.butter_bandpass_filter(ori_fecg, config.filter[0], config.filter[1], config.fs, axis=0)


    data = (aecg, ori_fecg, pre_fecg)
    return util.fecg_evaluate(config, data, fqrs_rpeaks, record_len, method_name=method_name)
