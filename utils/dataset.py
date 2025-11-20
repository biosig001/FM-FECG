import numpy as np
import scipy.signal
from sklearn.preprocessing import MinMaxScaler, scale
from torch.utils.data import Dataset

from conf.config import cfg
from utils import data_util as du


def windowing_sig(sig, labels, window_size=128):
    sig = du.pad_audio(sig, window_size)
    labels = du.pad_audio(labels, window_size)
    signals_window = du.enframe(sig, window_size)
    labels_window = du.enframe(labels, window_size)
    return signals_window, labels_window


def normalize_signal(signal):
    scaler = MinMaxScaler(feature_range=(-1, 1), copy=True, clip=True)
    return scaler.fit_transform(signal.T).T


def get_namelist(train=True, test_idx=0):
    names = du.get_namelist()
    if train:
        return [n for i, n in enumerate(names) if i != test_idx]
    return [names[test_idx]]


class FECGDataset(Dataset):
    """Dataset wrapper for ADFECGDB folds."""

    def __init__(
        self,
        c,
        train=True,
        seg_len=1000,
        fs=200,
        test_idx=0,
        aecg_channel=None,
    ):
        super().__init__()
        if aecg_channel is None:
            aecg_channel = [0]

        self.fs = fs
        self.train = train
        self.namelist = get_namelist(train, test_idx)
        self.aecg_channel = aecg_channel
        self.test_idx = test_idx
        self.filter = c.filter
        self.record_len = 0

        ecg_windows, label_windows, self.fqrs_rpeaks = self._prepare(seg_len)
        label_windows = normalize_signal(label_windows.squeeze(axis=1))
        label_windows = np.expand_dims(label_windows, axis=1)
        self.X_train = np.array(ecg_windows)
        self.Y_train = np.array(label_windows)

    def get_fqrs(self):
        return self.fqrs_rpeaks

    def get_record_len(self):
        return self.record_len

    def _read_data(self, name, aecg_channel):
        ecg, fecg, peaks = du.get_data_from_addb(name, aecg_channel)
        ecg = self._preprocess(ecg, origin_fs=1000)
        fecg = self._preprocess(fecg, origin_fs=1000)
        scale_fs = 1000 / self.fs
        peaks = np.asarray(np.floor_divide(peaks, scale_fs), "int64")
        return ecg, fecg, peaks

    def _preprocess(self, signal, origin_fs):
        signal = du.butter_bandpass_filter(signal, self.filter[0], self.filter[1], origin_fs)
        signal = du.iirnotch(signal, origin_fs)
        signal = scale(signal, axis=1)
        scale_fs = origin_fs / self.fs
        return scipy.signal.resample(signal, int(signal.shape[1] / scale_fs), axis=1)

    def _prepare(self, seg_len):
        ecg_all, labels, peak_all = None, None, None
        for name in self.namelist:
            for ch in self.aecg_channel:
                ecg, fecg, peaks = self._read_data(name, [ch])
                if ecg_all is None:
                    ecg_all = ecg
                    labels = fecg
                    peak_all = peaks
                else:
                    offset = ecg_all.shape[1]
                    ecg_all = np.append(ecg_all, ecg, axis=1)
                    labels = np.append(labels, fecg, axis=1)
                    peak_all = np.append(peak_all, peaks + offset)

        self.record_len = ecg_all.shape[-1]
        ecg_windows, label_windows = windowing_sig(ecg_all, labels, window_size=seg_len)
        return np.asarray(ecg_windows), np.asarray(label_windows), peak_all

    def __getitem__(self, index):
        return self.X_train[index, :, :], self.Y_train[index, :, :]

    def __len__(self):
        return self.X_train.shape[0]
