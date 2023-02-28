---
geometry: left=2cm,right=2cm,top=2cm,bottom=2cm
---

# A.I. Re:Vive Project Propsal
By [Arran Lyon](https://arranlyon.com) - March 2021

## Overview
A Unit Based Selection Model for composing original music from audio samples obtained from the [Sound and Vision](https://www.beeldengeluid.nl/en) archives.

[Re:Vive](https://revivethis.org/projects-and-releases/releases/) is an initiative that invites artists to create new music from this material by chopping up and selecting samples to compose with.
We propose an algorithmic way of composing in this method.

Much of the music created by the artists falls within electronic ambient, dance music and techno.
These genres are generally under-represented in prior work on algorithmic music, which tends to focus more on classical/folk and jazz (due to the avaliability of symbolic data sets).

This proposal outputs raw audio, rather than symbolc data (such as MIDI, sheet music etc), which is uncommon in this area of research due to the challange of creating high-fidelity waveforms.
Some work has had some sucess in generating waveforms (such as [WaveNet](https://deepmind.com/blog/article/wavenet-generative-model-raw-audio), or [Jukebox]()).
In this method however, we use the source material itself to produce the final music - the method instead puts the focus on _composition_ of musical units in assembeling samples.
A similar approach has been implemented with [CataRT](https://hal.archives-ouvertes.fr/hal-01161358/file/index.pdf) [6], where a large database of grainular units are used to resynthesis a target audio track.
While the idea of concatenative synthesis is somewhat old, we intend to use more modern techniques to represent, organise and select the sound units.



## Proposed Method


- Generative algorithm selects the next 'unit' (audio sample) to continue the musical passage from a starting seed.
It will assemble music not only horizontally (i.e. through time), but also vertically (i.e. harmony) over multiple layers (audio tracks).
Inspired by the methodology outlined in [1], it has been proven to work well with symbolic music data and use in speech synthesis systems (also relateable to some cognitive mechanisms in the learning of birdsong of finches [5]).

- The system works as follows: given a starting 'seed' unit, a series of models aim to indentify which unit is bested suited to continue the sequence from a bag of other units.

- A collection of models will score samples by their Semantic Relevance (how 'similar' thier sound content are), an optional Harmonic Fit score (rated how well they sound when played together), and their Concatenation Score (how well the candidate sample follows from the previous sample).
Combined, these scores rank all the avaliable units on how well they are suited to continue building up the track.
This process is continued until the music is generated.

- Autoencoder/VAE architecture proven effective for embedding musical elements for both symbolic data and audiowaveforms [2, 3].
These embeddings are the representation of the audio samples the models will work with when scoring their fit, rather than the audio itself.

- Audio features measures for feature vector: Amplitude/RMSE Envelope, Zero-crossing rate, frequency analysis, Band-energy ratio, Spectral centroid etc (summary playlist from [Valerio Velardo](https://www.youtube.com/playlist?list=PL-wATfeyAMNqIee7cH3q1bh4QJFAaeNv0)).


#### Embedding Model
- An autoencoder is a deep convolution model that compresses a feature vector $X_i$ into a latent representation $Z_i$.
Training involves reducing the input down into some low dimensional space (a 'bottleneck') such that a decoder can reconstruct the input $X_i^\prime$ given $Z_i$.
- This is developed and trained first, as the other models are conditional on the representation this model gives. 

#### Semantic Relevance and Harmonic Fit
- Both relativly simple networks that compare two vectors ($Z_1$ and $Z_2$) and returns a probability $\in [0, 1]$ they are from the same 'context' in the training data.
- In the case of the Semantic Relevance model, the context are units that are found close-by in the same track.
- The Harmonic fit returns the probability the two samples could be played together at the same time.
- The Harmonic fit model requires data of music that is isolated into component tracks.
(it could be that Semantic Relevance is good enough for this task, and so the harmonic model may be unnecessary).


#### Concatenation Model
- This is a sequence model that works with a sequence of vector representations.
Ideally use a Transformer Model as they are proven to be the state-of-the-art in sequence tasks for both music and natural languages (e.g. GPT-2).
Functions as follows:
    - Given a sequence of context vectors $Z_1, Z_2, \ldots, Z_n$, return the probability of candidate vector $Z_{n+1}$ in following the sequence. Maximise this probability.
    - Alternativly: Given a sequence of context vectors $Z_1, Z_2, \ldots, Z_n$, return the cosine similarity of the candidate vector $Z_{n+1}$ and expected next vector $Z^\prime_{n+1}$. Minimise this score.
- The transformer model can be trained in tandem with the Embedding model, thereby maximising the effectivness of the embeddings for this task.


#### Training
- Training of the full system can be implemented in an advisarial fashion to avoid stagnation in training and to generalise well.


#### Data

- Training Data collected from internet radio streams (e.g. [NTS](https://nts.live), [WorldwideFM](https://worldwidefm.net)), [Bandcamp](https://bandcamp.com), [SoundCloud](https://soundcloud.com), [Mixcloud](https://mixcloud.com) etc. 
Only require short passages (~30s) sampled from regular time intervals to obtain example music.
Additional material for the Embedding Model can be obtained from the [NSynth](https://magenta.tensorflow.org/datasets/nsynth) and [UrbanSound8k](https://urbansounddataset.weebly.com/urbansound8k.html) dataset.
- Final data for song generate are audio samples collected (and curated) from the Sound and Vision archive. Can be selected by hand or automatically.
- Data prep: auto segment training data into smaller units. 
Approaches include segmenting by beat/bar automatically identified with beat detection algorithms (easy on dance music), self-similarity [4], or even a random chunking.
We should also segment at different time scales to generalise the models and as a data augmentation.
- Segments are analysed to produce a feature vector to act as a 'fingerprint' of the audio content.
- We will not have separated channels for each track in the training data (i.e. isolated percussion, pads etc).
We can split tracks into separate frequency bands to isolate bass, mids and treble components of the track.


## Outcome


- Generate individual musical tracks, tailored by some hyper-parameters curated by a human.
- Output is several audio streams (~3 or 4) that will likely require post-processing, FX and mastering by hand to produce final audio.
- Each audio stream is constructed from audio of a certain length to fufill different roles (e.g. short samples construct percussive tracks, mid length samples create "chords", and longer samples act as synth/pads).
- Can further use [Matchering](https://github.com/sergree/matchering), an automatic mastering tool to produce final audio.
- Potential for infinite continous generation (presented as a 24hr online radio broadcast?)
- Software package for interactive colaboration between artist and machine (musical 'inpainting' [3]).
- Potential for a publication of the method and result.

#### Potential Challenges

- New and untested approach to artificial music generation - very experimental.
- Maintaining rhythmic timing.
_Possible solution:_ limit units to have lengths that correspond to quarter/eigth/half note lengths; compose music alongside a generated timecode 'track' for reference, inspired by the positional encoding scheme utilised in Transformer models.
- Data collection: slow if scraping from radio, requires large offline storage, 
- Computational resources. Dealing with raw audio requires deeper models which in turn requires more data to train on.
_Possible solution:_ outsource computational resources to dedicated hardware (e.g. [Lambda GPU Cloud](https://lambdalabs.com/service/gpu-cloud)).
- Encouraging repetition, but not to over do it.
_Possible Solution:_ limit which units the algorithm can select from to force it to change course. periodically choose novelty (i.e. not the highest ranked unit).


![Process diagram](proposal_process_diagram.png "process diagram")

![Individual models](proposal_model_diagrams.png "model diagrams")



## References

1. [_A unit selection methodology for music generation using deep neural networks_](https://computationalcreativity.net/iccc2017/ICCC_17_accepted_submissions/ICCC-17_paper_30.pdf), M. Bretan, G. Weinberg and L. Heck, 2016.

2. [_Learning Latent Representations of Music to Generate Interactive Musical Palettes_](http://ceur-ws.org/Vol-2068/milc7.pdf), A. Roberts, J. Engel, S. Oore, D. Eck, 2018.

3. [_Learning to traverse latent spaces for musical score inpainting_](https://arxiv.org/pdf/1907.01164.pdf), A. Pati, A. Lerch, G. Hadjeres, 2019.

4. [_Automatic Audio Segmentation Using a Measure of Audio Novelty_](http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.1040.9957&rep=rep1&type=pdf), J. Foote, 2000.

5. [_Songbirds work around computational complexity by learning song vocabulary independently of sequence_](https://www.nature.com/articles/s41467-017-01436-0), D. Lipkind et al., 2017.

6. [_Real-Time Corpus-Based Concatenative Synthesis with CataRT_](https://hal.archives-ouvertes.fr/hal-01161358/file/index.pdf), D. Schwarz et al, 2006
