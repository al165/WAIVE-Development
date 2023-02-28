import os
import sys
import argparse

import numpy as np
import scipy.signal

import librosa
from pysndfx import AudioEffectsChain
from tqdm.auto import tqdm

sys.path.append("../COMMON_UTILS/")
from utils import env_sample, get_audio_files, save_audio


def main():
    parser = argparse.ArgumentParser(
        description="Load a folder of audio, extract and save drum samples"
    )

    parser.add_argument(
        "dir",
        help="Directory of (separated) source audio to find drum samples",
    )

    parser.add_argument(
        "dest",
        help="Directory to save samples to. Will be created if does not exist",
    )

    parser.add_argument(
        "-s",
        "--separated",
        help="The DIR folder contains the separated stem folders. This will then only \
                load the `drum.wav` samples",
        default=False,
        action="store_true",
    )

    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)

    if args.separated:
        fps = []
        fns = []
        for root, _, files in os.walk(args.dir):
            if "drums.wav" in files:
                fps.append(os.path.join(root, "drums.wav"))
                fns.append(os.path.split(root)[-1])
    else:
        fps = get_audio_files(args.dir)
        fns = list(map(lambda fp: os.path.split(fp)[-1].split(".")[0], fps))

    print(f"found {len(fps)} audio files")

    lo_fx = AudioEffectsChain().lowpass(350)
    hi_fx = AudioEffectsChain().highpass(1000)

    fxs = [lo_fx, hi_fx]

    n_samples = 0
    for fp, save_fn in tqdm(zip(fps, fns)):
        y, sr = librosa.load(fp, 44100)

        processed = [f(y) for f in fxs]
        samples = []

        for p_y in processed:
            samples.extend(get_drum_samples(p_y, sr))

        n_samples += len(samples)

        for i, s in enumerate(samples):
            fn = f"{save_fn}_{i:02d}.wav"
            save_audio(s, sr, os.path.join(args.dest, fn))

    print(f"found and saved {n_samples} drum samples to {args.dest}")


def get_drum_samples(
    y: np.array,
    sr: int,
    threshold: float = 0.05,
    max_length: float = 1.5,
    min_length: float = 0.2,
    filter: bool = False,
    verbose: bool = False,
) -> list:

    """Detects and returns a list of drum samples. Ideally used with separated `drum.wav` audio if possible.

    Parameters
    ----------
    y : np.array
        Mono audio signal.
    sr : int
        Sample rate.
    threshold : float (optional)
        Level where after which sample is deemed to have ended. Default 0.05.
    max_length : float (optional)
        Maximum length of sample, in seconds. Default 1.5.
    min_length : float (optional)
        Minimum length of sample, in seconds. Default 0.2.
    filter : bool (optional)
        If True, filter audio before finding samples. TODO.
    verbose : bool (optional)
        Print information during processing. Default False.

    Returns
    -------
    samples : list[np.array]
        List of samples as np.array.

    """

    y = librosa.util.normalize(y)

    min_num_frames = librosa.time_to_frames(min_length, sr=sr, hop_length=512)

    env = np.max(librosa.util.frame(np.abs(y), 1024, 512), axis=0)
    delta = np.maximum(0, np.diff(env, prepend=0))
    peaks = scipy.signal.find_peaks(delta, prominence=0.2, distance=min_num_frames)[0]

    max_num_frames = librosa.time_to_frames(max_length, sr=sr, hop_length=512)
    env_cutoff = np.where(env < threshold)[0]
    env_cutoff = np.concatenate([env_cutoff, [np.inf]])

    if env_cutoff.size == 0:
        if verbose:
            print("no samples found")
        return []

    bounds = []
    for i, peak in enumerate(peaks):
        start = max(0, peak - 2)  # include padding which will be enveloped

        if i + 1 < len(peaks):
            next_peak = peaks[i + 1]
        else:
            next_peak = np.inf

        next_threshold = env_cutoff[np.searchsorted(env_cutoff, peak, side="right")]
        max_end = start + max_num_frames

        end = int(np.min([next_peak, next_threshold, max_end]))

        if end - start < min_num_frames:
            # add padding
            end = start + min_num_frames

        bounds.append([start, end])

    if verbose:
        print(f"found {len(bounds)} drum hits")

    samples = []
    for b in bounds:
        idxs = librosa.frames_to_samples(b, hop_length=512)
        sample = y[idxs[0] : idxs[1]]
        sample = env_sample(sample)
        samples.append(sample)

    return samples


if __name__ == "__main__":
    main()
