import os
import argparse

from scipy.io import wavfile


def main():
    _desc = "This program splits a long audio file into clips of specified duration and saves them to a separate folder"

    parser = argparse.ArgumentParser(description=_desc)

    parser.add_argument(
        "--length",
        "-l",
        required=False,
        default=30,
        type=int,
        help="length of clips (seconds). Default 30.",
    )

    parser.add_argument(
        "--skip",
        "-s",
        required=False,
        default=60,
        type=int,
        help="skip time between clips (seconds). Default 60.",
    )

    parser.add_argument(
        "--dest",
        "-d",
        required=False,
        default="streams/",
        type=str,
        help="destination folder to save clips. Default '<CWD>/streams/'",
    )

    parser.add_argument("file")

    args = parser.parse_args()

    # parse destination folder (if not absolute)
    dest = args.dest
    if not os.path.isabs(dest):
        dest = os.path.join(os.getcwd(), dest)

    os.makedirs(dest, exist_ok=True)

    print(f"Saving clips to {dest}")

    # get filename
    fn = os.path.split(args.file)[-1]
    fn = fn.split(".")[0]

    # open audio
    sr, y = wavfile.read(args.file)

    # split clips
    length = int(sr * args.length)
    skip = int(sr * args.skip)

    x = skip
    clips = []

    while x < len(y):
        clip = y[x : x + length]
        clips.append(clip)

        x += length + skip

    print(f"segmenting {len(clips)} clips")

    # save clips
    for i in range(len(clips)):
        d_fn = f"{fn}_{i:04d}.wav"
        print(f"saving {os.path.join(dest, d_fn)}")
        wavfile.write(os.path.join(dest, d_fn), sr, clips[i])

    print("DONE")


if __name__ == "__main__":
    main()
