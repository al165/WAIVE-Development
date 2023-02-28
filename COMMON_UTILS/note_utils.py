import os
import sys
import pickle as pkl

import numpy as np
import matplotlib.pyplot as plt

import librosa
import librosa.display

sys.path.extend(['../COMMON_UTILS'])
from utils import split_audio_bars, plot_audio, env_sample, play



def make_note_grid(notes_chroma, threshold=0.3, steps=16, velocity=True):
    step_size = notes_chroma.shape[1]//steps
    note_grid = np.zeros((steps, 12))
    
    for i in range(steps):
        chroma = notes_chroma[:, i*step_size:(i+1)*step_size]
        if chroma.max() < threshold:
            continue
        dist = np.sum(chroma, axis=1)
        n = np.argmax(dist)
        
        if velocity:
            note_grid[i, n] = dist.max()/step_size
        else:
            note_grid[i, n] = 1
            
    return note_grid


def make_note_sequence(note_grid, threshold=0.5):
    '''
    note = (note_value, start_grid, length, velocity)
    '''
    note_sequence = []
    last_note = None
    start_time = None
    velocity = 0
    
#     note_grid[np.where(note_grid < threshold)] = 0

    for i in range(len(note_grid)):
        if note_grid[i].max() < threshold:
            if start_time is not None and last_note is not None:
                note_sequence.append((last_note, start_time, i - start_time, velocity))
                start_time = None
                last_note = None
                velocity = 0

            continue

        n = np.argmax(note_grid[i])
        velocity = float(max(velocity, note_grid[i].max()))

        if last_note is None:
            last_note = int(n)
            start_time = int(i)
            continue

        if n == last_note:
            continue

        note_sequence.append((last_note, start_time, i - start_time, velocity))
        start_time = int(i)
        last_note = int(n)
        velocity = 0

    if start_time is not None and last_note is not None:
        note_sequence.append((last_note, start_time, 16-start_time, velocity))
        
    return note_sequence

def note_sequence_to_grid(note_sequence, min_vel=0.5):
    note_grid = np.zeros((16, 12))
    for n in note_sequence:
        vel = n[3]*(1-min_vel) + min_vel
        note_grid[n[1]:n[1]+n[2], n[0]] = vel
        
    return note_grid

def synthesise_note_sequence(note_sequence, sr=22050, length=44100, midi_pitch=36):
    y_pred_bass = np.zeros(length)
    step_samples = len(y_pred_bass) // 16
    for n in note_sequence:
        start = n[1]*step_samples
        length = n[2]*step_samples
        pitch = midi_pitch + n[0]

        tone = librosa.tone(librosa.midi_to_hz(pitch), sr=sr, length=length)
        tone = env_sample(tone, 256) * n[3]
        y_pred_bass[start:start+length] += tone
    y_pred_bass = env_sample(y_pred_bass, 1024)
    
    return y_pred_bass


def get_notes(y: np.ndarray, sr: int, power: float = 10) -> np.ndarray:
    chroma_cq = librosa.feature.chroma_cqt(y=np.tile(y, 2), bins_per_octave=48, sr=sr)
    chroma_cq = chroma_cq[:, :chroma_cq.shape[1]//2]
    
    rms = librosa.feature.rms(y=y)[0][:chroma_cq.shape[1]]
    weights = rms / rms.max()
    weights[np.where(rms < 0.01)] = 0
    
    notes = np.power(chroma_cq, power) * weights
    
    return notes


def transpose_note_sequence(note_sequence, k):
    result = []
    for n in note_sequence:
        m = ((n[0]+k)%12, n[1], n[2], n[3])
        result.append(m)
        
    return result


def plot_note_grid(note_grid, ax=None, grid=False):
    if ax is None:
        fig, ax = plt.subplots()
        
    ax.matshow(note_grid.T, origin='lower', cmap='gray_r', vmin=0, vmax=1)
    ax.yaxis.set_major_formatter(librosa.display.ChromaFormatter())
    ax.yaxis.set_ticks(np.arange(12))
    ax.xaxis.set_ticks(np.arange(len(note_grid)))
    ax.xaxis.set_ticklabels([str(t) for t in np.arange(1, note_grid.shape[0]+1)])
    if grid:
        ax.grid(which='both')
    
    return ax

def plot_note_sequence(note_sequence, midi_min=24, length=2.0, ax=None):
    if ax is None:
        fig, ax = plt.subplots()

    step = length / 16

    for n in note_sequence:
        start = n[1]*step
        end = start + n[2]*step
        pitch = 24 + n[0]

        ax.plot((start, end), (pitch, pitch), color='black', lw=4, alpha=n[3])
    ax.set_xlim(0, length)
    ax.set_ylabel("MIDI Note")
    return ax
