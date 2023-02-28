import os
import warnings

import numpy as np

import librosa

import torch
import torchaudio


def feature_extractor(signal: np.array, sf: int) -> dict:

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        mfccs = librosa.feature.mfcc(signal, sf)
        mfccs -= mfccs.mean()
        mfccs /= mfccs.std()

        mfccs_mean = np.mean(mfccs, axis=1)
        mfccs_std = np.std(mfccs, axis=1)
        mfccs_mfod = np.mean(
            np.diff(mfccs, axis=1), axis=1
        )  # mean first order difference

        chromo = librosa.feature.chroma_stft(signal, sf)
        chromo_mean = np.mean(chromo, axis=1)
        chromo_std = np.std(chromo, axis=1)

    onset = librosa.onset.onset_strength(signal, sf)
    onenv = np.zeros(8)
    hop = max(1, int(len(onset) / 8))
    for i in range(8):
        sliced = onset[hop * i : hop * (i + 1)]
        if len(sliced) == 0:
            x = 0
        else:
            x = np.nanmean(sliced)
        if np.isfinite(x):
            onenv[i] = x

    zcr = librosa.feature.zero_crossing_rate(signal)
    zcr_mean = np.array([zcr.mean()])
    zcr_std = np.array([zcr.std()])
    zcr_mfod = np.array([np.mean(np.diff(zcr))])

    features = np.concatenate(
        [
            mfccs_mean,
            mfccs_std,
            mfccs_mfod,
            chromo_mean,
            chromo_std,
            zcr_mean,
            zcr_std,
            zcr_mfod,
            onenv,
        ],
    )

    length = len(signal) / sf

    data = {"features": features, "length": length}

    return data


def feature_extractor_torch_ms(
    signal: np.array, sf: int = 44100, slices: int = 8, reduce=torch.mean
):
    """
    Parameters
    ----------
    signal : np.array
    sf : int
    slices : int (optional)
        Defualt 8.
    reduce : callable (optional)
        Default torch.mean

    Returns
    -------
    data : dict
        {"features", "length"}
    """

    mel_spectrogram = torchaudio.transforms.MelSpectrogram(
        sample_rate=sf,
        n_fft=1024,
        hop_length=512,
        n_mels=64,
    )

    ms = mel_spectrogram(torch.tensor(signal, dtype=torch.float))
    partitions = torch.tensor_split(ms, slices, dim=-1)
    vecs = list(map(lambda x: reduce(x, dim=-1), partitions))
    vec = torch.concat(vecs)
    vec = torch.nan_to_num(vec, nan=0.0)
    vec /= vec.max()

    data = {"features": vec, "length": len(signal) / sf}

    return data


def feature_extractor_from_file(fp: str, method: str = "torch_ms") -> dict:
    """
    Parameters
    ----------
    fp : str
    method : {'torch_ms', 'old'}

    Returns
    -------
    data : dict
        {"features", "length", "fp", "fn"}
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        signal, sf = librosa.load(fp, None)

    if method == "torch_ms":
        data = feature_extractor_torch_ms(signal, sf)
    else:
        data = feature_extractor(signal, sf)
    data["fp"] = fp
    data["fn"] = os.path.split(fp)[-1]

    return data
