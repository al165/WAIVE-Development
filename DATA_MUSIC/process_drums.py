import os
import sys
import argparse
import pickle as pkl

import warnings

warnings.filterwarnings("ignore")

from tqdm.auto import tqdm
import matplotlib.pyplot as plt

import torch

from madmom.features import DBNDownBeatTrackingProcessor, RNNDownBeatProcessor

sys.path.append("../COMMON_UTILS/")
from utils import plot_beat_grid
from drum_processor import DrumProcessor, getDownbeats


def main():
    _desc = "Recursively process a folder of separated music and compute drum grids and extract drum samples."
    parser = argparse.ArgumentParser(description=_desc)

    parser.add_argument("source")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("-d", "--device", default="cpu", choices=["cpu", "cuda"])

    args = parser.parse_args()

    dp = DrumProcessor()
    W_0 = dp.getInitialTemplates("../AUDIO_SEPARATION/drum_templates.pkl")

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not avaliable, using CPU instead")
        args.device = "cpu"

    device = torch.device(args.device)

    roots = []

    for root, _, _ in os.walk(args.source):
        if os.path.split(root)[-1] != "DRUMS":
            continue

        roots.append(root)

    print(f'Found {len(roots)} folders')

    for root in tqdm(roots):
        if args.verbose:
            print(f"processing {root}")
        db_path = os.path.join(root, "..", "downbeats.pkl")

        if not os.path.exists(db_path) or args.overwrite:
            if args.verbose:
                print(" - computing downbeats")
            downbeats = getDownbeats(os.path.join(root, "..", "source.wav"))

            with open(db_path, "wb") as f:
                pkl.dump(downbeats, f)

        else:
            if args.verbose:
                print(" - found downbeats.pkl")
            with open(db_path, "rb") as f:
                downbeats = pkl.load(f)

        data = dp.process(
            os.path.join(root, "drums.wav"),
            downbeats=downbeats,
            verbose=args.verbose,
            W=W_0,
            device=device,
        )

        if args.verbose:
            print(" - saving")
        dp.saveOutput(data, root)

        # save thumbnail of beat grids
        fig, ax = plt.subplots(figsize=(15, 4))
        ax = plot_beat_grid(data["grids"].mean(axis=0), ax=ax)
        ax.set_title(os.path.split(root)[0])
        fig.tight_layout()
        fig.savefig(os.path.join(root, "grid_thumbnail.png"), facecolor="white")


if __name__ == "__main__":
    main()
