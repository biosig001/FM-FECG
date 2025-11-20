import numpy as np
import pyedflib
import scipy.signal
import wfdb
from scipy.signal import butter, filtfilt, sosfiltfilt
from sklearn.preprocessing import scale

from conf.config import cfg


ADD_B_RECORDS = ["r01.edf", "r04.edf", "r07.edf", "r08.edf", "r10.edf"]


def get_namelist():
    return ADD_B_RECORDS.copy()


def get_data_from_addb(name, channel=None, return_fecg=True):
    """Load a record from the ADFECGDB dataset."""
    if channel is None:
        channel = [0]
    path = cfg().ADFECGDB + "/"
    reader = pyedflib.EdfReader(path + name)

    # Channel 0 is FECG, abdominal leads start at index 1
    ecg = np.stack([reader.readSignal(ch + 1) for ch in channel], axis=0)
    ann = wfdb.rdann(path + name, "qrs", sampfrom=0, sampto=60000 * 5)
    peaks = ann.sample

    if not return_fecg:
        return ecg, peaks

    fecg = reader.readSignal(0).reshape(1, -1)
    return ecg, fecg, peaks


def __butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return b, a


def butter_bandpass_filter(data, lowcut, highcut, fs, order=3, axis=1):
    b, a = __butter_bandpass(lowcut, highcut, fs, order=order)
    return filtfilt(b, a, data, axis=axis)


def iirnotch(data, fs):
    """Remove 50/60Hz powerline noise."""
    w3, w4 = scipy.signal.iirnotch(50, 50, fs=fs)
    w5, w6 = scipy.signal.iirnotch(60, 50, fs=fs)
    data = scipy.signal.filtfilt(w3, w4, data, axis=1)
    data = scipy.signal.filtfilt(w5, w6, data, axis=1)
    return data


def preprocess(signal, filter_range, origin_fs, target_fs, remove_pl=False):
    """Bandpass + notch + resample preprocessing."""
    if filter_range is not None:
        signal = butter_bandpass_filter(signal, filter_range[0], filter_range[1], origin_fs)
    if remove_pl:
        signal = iirnotch(signal, origin_fs)
    signal = scale(signal, axis=1)
    scale_fs = origin_fs / target_fs
    return scipy.signal.resample(signal, int(signal.shape[1] / scale_fs), axis=1)


def pad_audio(audio, segment_samples):
    channels_num, audio_samples = audio.shape
    segments_num = int(np.ceil(audio_samples / segment_samples))
    pad_samples = segments_num * segment_samples - audio_samples
    return np.concatenate((audio, np.zeros((channels_num, pad_samples))), axis=1)


def enframe(sig, segment_samples):
    audio_samples = sig.shape[1]
    hop_samples = segment_samples // 2
    segments = []
    pointer = 0
    while pointer + segment_samples <= audio_samples:
        segments.append(sig[:, pointer : pointer + segment_samples])
        pointer += hop_samples
    return np.array(segments)


def deframe(segments):
    def _is_integer(x: float) -> bool:
        return x - int(x) < 1e-10

    segments_num, _, segment_samples = segments.shape
    if segments_num == 1:
        return segments[0]
    assert _is_integer(segment_samples * 0.25)
    assert _is_integer(segment_samples * 0.75)

    output = []
    output.append(segments[0, :, 0 : int(segment_samples * 0.75)])
    for i in range(1, segments_num - 1):
        output.append(segments[i, :, int(segment_samples * 0.25) : int(segment_samples * 0.75)])
    output.append(segments[-1, :, int(segment_samples * 0.25) :])
    output = np.concatenate(output, axis=-1)
    return output.flatten()

