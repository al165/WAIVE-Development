import os
import sys

import argparse

sys.path.append("../COMMON_UTILS/")
from utils import run_cmd


def main():
    parser = argparse.ArgumentParser(
        description="collect samples from process folder that are already labelled"
    )

    parser.add_argument("folder")
    parser.add_argument("save_folder")
    parser.add_argument(
        "-d",
        "--dry",
        action="store_true",
        help="dry run (does not copy samples, prints command",
    )

    args = parser.parse_args()

    os.makedirs(args.save_folder, exist_ok=True)

    print("collecting samples")
    sample_paths = dict()
    for root, folders, _ in os.walk(args.folder):
        if "drum_samples" != os.path.split(root)[-1]:
            continue

        for class_ in folders:
            if class_ not in sample_paths:
                sample_paths[class_] = []

            for _, _, files in os.walk(os.path.join(root, class_)):
                for fn in files:
                    if fn.split(".")[-1] not in ["wav", "mp3", "ogg", "flac"]:
                        continue

                    sample_paths[class_].append(os.path.join(root, class_, fn))

    # print(sample_paths)
    print("copying to samples folder")

    for class_, samples in sample_paths.items():

        os.makedirs(os.path.join(args.save_folder, class_), exist_ok=True)

        for i, sp in enumerate(samples):
            ext = sp.split(".")[-1]
            name = f"{class_}_{i:03d}.{ext}"
            new_path = os.path.join(args.save_folder, class_, name)

            if args.dry:
                print(f"{sp}   ==>  {new_path}")
            else:
                cmd = ["cp", sp, new_path]
                run_cmd(cmd)


if __name__ == "__main__":
    main()
