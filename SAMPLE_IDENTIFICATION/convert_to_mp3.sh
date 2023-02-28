#!/bin/bash

for i in `find ./SYNTH_SAMPLES -name "*.wav" -type f`; do
    echo "${i}"
    mkdir -p "converted/$(dirname $i)"
	ffmpeg -n -hide_banner -loglevel error -i "${i}" "converted/${i%.*}.mp3"
done

