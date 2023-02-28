## Drum Samples

Obtain drum samples from audio:

- run `python ../COMMON_UTILS/separate_folder.py ./SOURCES/<folder> ./SEPARATED/<folder>` to separate out drum.wav
- run `python ./drum_sample_collection.py ./SOURCES/<folder> ./DRUM_SAMPLES/<folder> -s` to generate the drum samples


To generate `sample_embeddings.pkl` necessary for drum generation, open `../GENERATION/Full Drum Generation v2.ipynb` and run first 12 cells.


## Synth Sample

After extracting all the synth samples using `Synth Collector.ipynb`, run all the cells in `Synth Samples Embedding.ipynb` to create `synth_samples_embedding.pkl`.