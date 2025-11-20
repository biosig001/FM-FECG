import time
from typing import Any, Callable, Optional, Tuple

import numpy as np
import scipy.stats as stats
from scipy.signal import spectrogram
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import scale
import torch

from utils.dp_fun import exclude_ann_err
from utils.qrs_util import find_qrs


def ignore_side(r_ref, r_ans, fs, length, ignore_sec=10):
    new_ref, new_ans = [], []
    on, off = ignore_sec * fs, length - ignore_sec * fs
    for series in r_ref:
        new_ref.append([p for p in series if on < p < off])
    for series in r_ans:
        new_ans.append([p for p in series if on < p < off])
    return new_ref, new_ans


def evaluate(r_ref, r_ans, fs=200, thr=30, ignore_sec=0, length=10, print_msg=True, return_mae=False):
    if ignore_sec > 0:
        r_ref, r_ans = ignore_side(r_ref, r_ans, fs, length=length, ignore_sec=ignore_sec)
    all_tp, all_fn, all_fp = 0, 0, 0
    tol = int(thr * fs / 1000)
    errors = []
    for ref, ans in zip(r_ref, r_ans):
        tp = fp = fn = 0
        detect_loc = 0
        for target in ref:
            loc = np.where(np.abs(ans - target) <= tol)[0]
            detect_loc += len(loc)
            if len(loc) >= 1:
                tp += 1
                fp += len(loc) - 1
                errors.append((target - ans[loc[0]]) / fs)
            else:
                fn += 1
        fp += len(ans) - detect_loc
        all_tp += tp
        all_fp += fp
        all_fn += fn

    recall = float(all_tp) / (all_tp + all_fn) if (all_tp + all_fn) > 0 else 0
    precision = float(all_tp) / (all_tp + all_fp) if (all_tp + all_fp) > 0 else 0
    f1_score = 2 * recall * precision / (recall + precision + 1e-8)
    mae = np.mean(np.abs(errors)) if errors else 0.0
    if print_msg:
        print(f"recall:{recall*100:.2f}  precision:{precision*100:.2f}  F1:{f1_score:.4f}")
    if return_mae:
        return recall, precision, f1_score, mae
    return recall, precision, f1_score


def PRD(original_signal, reconstructed_signal):
    numerator = np.sum((original_signal - reconstructed_signal) ** 2)
    denominator = np.sum(original_signal ** 2)
    return np.sqrt(numerator / denominator) * 100





def spectral_correlation(signal1, signal2, fs=1.0, nperseg=256):
    _, _, Sxx1 = spectrogram(signal1, fs=fs, nperseg=nperseg)
    _, _, Sxx2 = spectrogram(signal2, fs=fs, nperseg=nperseg)
    return np.corrcoef(Sxx1.ravel(), Sxx2.ravel())[0, 1]


def evaluate_signal(ground_, pred_, fs=200):
    ground = scale(ground_)
    pred = scale(pred_)
    pcc, _ = stats.pearsonr(ground, pred)
    pcc = abs(pcc)
    prd = PRD(ground, pred)
    spec_corr = spectral_correlation(ground, pred, fs=fs)
    mae = np.mean(np.abs(ground - pred))
    mse = np.mean(np.power(ground - pred, 2))
    return pcc, prd, spec_corr, mae, mse


def fecg_evaluate(config, data, fqrs_rpeaks, record_len, method_name: str = "flow"):
    aecg, ori_fecg, pre_fecg = data
    pred_peaks = find_qrs(pre_fecg, fs=config.fs, peak_search="custom")
    if config.db == "addb" and config.test_idx == 4:
        fqrs_rpeaks, pred_peaks = exclude_ann_err(fqrs_rpeaks, pred_peaks, config.fs)

    recall, precision, f1_score, rpeak_mae = evaluate(
        [fqrs_rpeaks],
        [pred_peaks],
        fs=config.fs,
        thr=config.qrs_thr,
        length=record_len,
        print_msg=False,
        return_mae=True,
    )
    pcc, prd, spec_corr, mae, mse = evaluate_signal(ori_fecg, pre_fecg, fs=config.fs)
    results = {
        "recall": recall,
        "precision": precision,
        "f1_score": f1_score,
        "rpeak_mae": rpeak_mae,
        "pcc": pcc,
        "prd": prd,
        "spec_corr": spec_corr,
        "mae": mae,
        "mse": mse,

    }
    print(
        f"{method_name} - F1: {f1_score:.4f}, PCC: {pcc:.4f}, Spec_Corr: {spec_corr:.4f}, "
        f"PRD: {prd:.2f}, MAE: {mae:.4f}"
    )
    return results


def timed_call(
    fn: Callable,
    *args: Any,
    sync_cuda: bool = True,
    cuda_device: Optional[torch.device] = None,
    **kwargs: Any,
) -> Tuple[Any, float]:
    if sync_cuda and torch.cuda.is_available():
        torch.cuda.synchronize(cuda_device)
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    if sync_cuda and torch.cuda.is_available():
        torch.cuda.synchronize(cuda_device)
    elapsed = time.perf_counter() - t0
    return out, elapsed
