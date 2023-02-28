import os
import argparse
import pickle as pkl

from tqdm.auto import tqdm

#from music_processor import MusicProcessor
from drum_processor import DrumProcessor


def main():

    parser = argparse.ArgumentParser(
        description="Process a specified folder to obtain separate bars and other metadata ready for processing"
    )

    parser.add_argument("source")

    args = parser.parse_args()

    source = args.source
    source_folder = f"./SOURCES/{source}/"
    separated_folder = f"./SEPARATED/{source}/mdx_extra/"
    save_folder = f"./PROCESSED/{source}/"

    if not os.path.exists(separated_folder):
        print(
            f" - {separated_folder} not found! need to run separated_folder.py first?"
        )
        return

    if not os.path.exists(save_folder):
        print(f" - making {save_folder}")
        os.mkdir(save_folder)


    mp = MusicProcessor()

    fps = []

    for root, _, files in os.walk(source_folder):
        for f in files:
            if f.split(".")[-1] not in ["wav", "flac", "ogg"]:
                continue

            fps.append(os.path.join(root, f))

    for fp in tqdm(fps):
        print(fp)
        data = mp(fp, separated_folder)

        with open(os.path.join(save_folder, data["fn"] + ".pkl"), "wb") as f:
            pkl.dump(data, f)

    print("\nDONE\n")


if __name__ == "__main__":
    main()
