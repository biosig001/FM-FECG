import numpy as np
from scipy.signal import butter, sosfiltfilt


def _bandpass_filter(ecg, fs, low=5, high=15, order=1):
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, ecg)


def peak_detect(data, spacing=1, limit=None):
    ln = data.size
    x = np.zeros(ln + 2 * spacing)
    x[:spacing] = data[0] - 1e-6
    x[-spacing:] = data[-1] - 1e-6
    x[spacing:spacing + ln] = data
    peak_candidate = np.ones(ln, dtype=bool)
    for s in range(spacing):
        start = spacing - s - 1
        h_b = x[start: start + ln]
        start = spacing
        h_c = x[start: start + ln]
        start = spacing + s + 1
        h_a = x[start: start + ln]
        peak_candidate &= np.logical_and(h_c > h_b, h_c > h_a)
    ind = np.argwhere(peak_candidate).reshape(-1)
    if limit is not None:
        ind = ind[data[ind] > limit]
    return ind


def pan_peak_detect(detection, fs):
    min_distance = int(0.25 * fs)
    signal_peaks = [0]
    noise_peaks = []
    SPKI = 0.0
    NPKI = 0.0
    threshold_I1 = 0.0
    threshold_I2 = 0.0
    RR_missed = 0
    index = 0
    indexes = []
    missed_peaks = []
    peaks = []

    for i in range(len(detection)):
        if 0 < i < len(detection) - 1:
            if detection[i - 1] < detection[i] and detection[i + 1] < detection[i]:
                peak = i
                peaks.append(i)

                if detection[peak] > threshold_I1 and (peak - signal_peaks[-1]) > 0.25 * fs:
                    signal_peaks.append(peak)
                    indexes.append(index)
                    SPKI = 0.125 * detection[signal_peaks[-1]] + 0.875 * SPKI
                    if RR_missed != 0 and signal_peaks[-1] - signal_peaks[-2] > RR_missed:
                        missed_section_peaks = peaks[indexes[-2] + 1:indexes[-1]]
                        missed_section_peaks2 = []
                        for missed_peak in missed_section_peaks:
                            if (
                                missed_peak - signal_peaks[-2] > min_distance
                                and signal_peaks[-1] - missed_peak > min_distance
                                and detection[missed_peak] > threshold_I2
                            ):
                                missed_section_peaks2.append(missed_peak)

                        if len(missed_section_peaks2) > 0:
                            missed_peak = missed_section_peaks2[np.argmax(detection[missed_section_peaks2])]
                            missed_peaks.append(missed_peak)
                            signal_peaks.append(signal_peaks[-1])
                            signal_peaks[-2] = missed_peak

                else:
                    noise_peaks.append(peak)
                    NPKI = 0.125 * detection[noise_peaks[-1]] + 0.875 * NPKI

                threshold_I1 = NPKI + 0.25 * (SPKI - NPKI)
                threshold_I2 = 0.5 * threshold_I1

                if len(signal_peaks) > 8:
                    RR = np.diff(signal_peaks[-9:])
                    RR_ave = int(np.mean(RR))
                    RR_missed = int(1.66 * RR_ave)

                index = index + 1

    first_possible_peak = np.argmax(detection[0 : int(0.25 * fs)])
    if detection[first_possible_peak] > SPKI:
        signal_peaks[0] = first_possible_peak
    else:
        signal_peaks.pop(0)
    return np.array(signal_peaks)


def find_qrs(ecg, fs, peak_search="custom"):
    ecg = _bandpass_filter(ecg, fs=fs, low=5, high=15, order=1)
    diff = np.diff(ecg)
    squared = diff * diff
    window = int(0.08 * fs)
    mwa = np.convolve(squared, np.ones(window), mode="same") / window
    if peak_search == "original":
        peaks = pan_peak_detect(mwa, fs)
    else:
        peaks = peak_detect(mwa, int(0.2 * fs))
    return peaks

