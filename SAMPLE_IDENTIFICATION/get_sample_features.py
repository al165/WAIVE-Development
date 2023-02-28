import os
import sys
import argparse
import pickle as pkl

from pysndfx import AudioEffectsChain

import torch

from tqdm.auto import tqdm

sys.path.append("../UNIT_EMBEDDING/")
from feature_extractor import feature_extractor_from_file


def main():
    parser = argparse.ArgumentParser(
        description="Collect feature vectors of sample folder and save along with file paths"
    )

    parser.add_argument(
        "dir",
        help="Directory of audio samples",
    )

    parser.add_argument(
        "-o",
        "--out",
        help="Output file to save data too. Default `sample_features.pkl`.",
        default="sample_features.pkl",
        required=False,
    )

    args = parser.parse_args()

    if args.out[-4:] != ".pkl":
        args.out.append(".pkl")

    all_sample_features = []
    all_sample_names = []

    for root, _, files in os.walk(args.dir):
        for f in tqdm(files):
            if f.split(".")[-1] not in ["wav", "mp3", "ogg", "flac"]:
                continue

            feature_data = feature_extractor_from_file(
                os.path.join(root, f),
                method="torch_ms",
            )
            all_sample_features.append(feature_data["features"])
            all_sample_names.append(os.path.join(root, f))

    feature_tensors = torch.stack(
        all_sample_features
        #[torch.tensor(x, dtype=torch.float) for x in all_sample_features]
    )

    with open(args.out, "wb") as f:
        print(f"Saving to {os.path.abspath(args.out)}")
        pkl.dump((feature_tensors, all_sample_names), f)


if __name__ == "__main__":
    main()
