import os
import sys
import argparse
import pickle as pkl

import numpy as np

import soundfile as sf
from tqdm.auto import tqdm

sys.path.extend(["../COMMON_UTILS/", "../DATA_MUSIC/"])
from music_processor import MusicProcessor
from utils import split_audio_bars, env_sample, save_audio, hash_audio


def get_samples(y: np.array, trig: np.array) -> list:
    """Given a audio array and a beat grid, split audio into drum samples."""
    trig_idxs = (np.where(trig > 0)[0] * len(y) / len(trig)).astype("int")
    trig_idxs = np.concatenate([trig_idxs, [len(y)]])

    samples = []
    for i in range(len(trig_idxs) - 1):
        samples.append(y[trig_idxs[i] : trig_idxs[i + 1]])

    return samples


def collect_all_drum_samples(data: dict) -> list:
    """From a processed audio file, collect a list of all the drum samples."""
    n_bars = len(data["bars"])
    drum_bars = split_audio_bars(data["drum_audio"], data["downbeats"], data["sr"])
    samples = []
    bar_data = []

    mp = MusicProcessor()

    for i, (b, t) in enumerate(zip(drum_bars, data["trig"])):
        lo_filtered = mp.lowpass(b)
        hi_filtered = mp.highpass(b)

        lo_samples = get_samples(lo_filtered, t[1])
        hi_samples = get_samples(hi_filtered, t[0])

        samples.extend(lo_samples)
        samples.extend(hi_samples)

        bar_data.append(
            {
                "lo_samples": lo_samples,
                "hi_samples": hi_samples,
                "trig": t,
                "sr": data["sr"],
                "fn": data["fn"],
                "bar_num": i,
            }
        )

    return bar_data


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dir",
        required=True,
        help="Directory of folder of processed audio (.pkl files)",
    )

    parser.add_argument(
        "--dest",
        required=True,
        help="Folder to save audio samples to",
    )

    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)

    all_samples = []
    all_bars = []

    for root, _, files in os.walk(args.dir):
        for fn in files:
            if fn.split(".")[-1] != "pkl":
                continue

            with open(os.path.join(root, fn), "rb") as f:
                data = pkl.load(f)

            bar_data = collect_all_drum_samples(data)

            for b in bar_data:
                all_samples.extend(b["lo_samples"])
                all_samples.extend(b["hi_samples"])

            all_bars.extend(bar_data)

    print(f"Collected {len(all_samples)} drum samples")

    print("Saving all bar data...")
    with open(os.path.join(args.dest, "all_bars.pkl"), "wb") as f:
        pkl.dump(all_bars, f)

    print("Saving all samples...")
    for sample in tqdm(all_samples):
        new_name = f"{hash_audio(sample)}.wav"
        save_audio(sample, 44100, os.path.join(args.dest, new_name))


if __name__ == "__main__":
    main()
