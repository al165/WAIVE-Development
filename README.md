# WAIVE - Development
Collection of notebooks and scripts for data scraping, decomposition, analysis, model training and generation for WAIVE: an online, AI assisted tool to create electronic drum loops in realtime using audio samples collected from archive sound banks.

This is a development repo, and there are many redundant and old notebooks and scripts.

Due to filesize restrictions, copywrite, and the format of Jupyter Notebooks files, this repo does *not* contain the following:
- music and sound files (.mp3, .wav)
- precomputed data (.pkl)
- earlier trained models
- cell outputs in the notebooks themselves

Therefore, in a freshly cloned repo, data must be collected and analysed, and models trained by hand.

## Current Pipeline
### Musical Data Collection and Analysis
- Follow steps in ```DATA_MUSIC/README.md``` (requires [demucs](https://github.com/facebookresearch/demucs))

### Sample Collection
- Follow steps in ```SAMPLE_IDENTIFICATION/README.md```

### Model Training and Generation
