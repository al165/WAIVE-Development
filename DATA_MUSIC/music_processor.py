import os
import warnings
import pickle as pkl

import numpy as np
import scipy.signal

import librosa
from madmom.features import DBNDownBeatTrackingProcessor, RNNDownBeatProcessor


warnings.filterwarnings("ignore")

SR = 44100


class MusicProcessorV1:
    def __init__(
        self,
        sr: int = SR,
        filter_order: int = 3,
        Wn_lo: float = 0.01,  #  221Hz @ 44100
        Wn_hi: float = 0.1,   # 2210Hz @ 44100
    ):
        self.sr = sr

        # generate the filter coefficients
        self.hi_coefs = scipy.signal.butter(filter_order, Wn_hi, "highpass")
        self.lo_coefs = scipy.signal.butter(filter_order, Wn_lo, "lowpass")

    def __call__(
        self, audio_path: str, separated_folder: str = "", verbose: bool = False
    ) -> dict:
        """Returns a dict of the following form:

        data = {
            'sr': int,
            'fn': str,
            'audio_path': str,
            'separated_folder': str,
            'bpm': float,
            'audio': np.array,
            'ts': np.array,
            'drum_audio': np.array,
            'downbeats': np.array,
            'bars': list[np.array],
            'trig': list[np.array],
        }
        """

        if verbose:
            print(f" - loading {audio_path}")

        fn = os.path.split(audio_path)[-1].split(".")[0]

        # open audio
        audio, _ = librosa.load(audio_path, sr=self.sr)
        ts = librosa.samples_to_time(np.arange(len(audio)), sr=self.sr)

        data = {
            "sr": self.sr,
            "fn": fn,
            "audio_path": audio_path,
            "separated_folder": separated_folder,
            "audio": audio,
            "ts": ts,
            "drum_audio": None,
        }

        if verbose:
            print(f" - getting downbeats")

        downbeats = self.processBeats(audio_path)
        data["downbeats"] = downbeats

        # estimate BPM
        bpm = 60 / (np.mean(np.diff(downbeats)) / 4)
        data["bpm"] = bpm

        # get drum information
        if separated_folder:
            if verbose:
                print(f" - loading drums")
            drum_audio, _ = librosa.load(
                os.path.join(separated_folder, fn, "drums.wav"), sr=self.sr
            )
            data["drum_audio"] = drum_audio

        if verbose:
            print(f" - making bars")

        # get bars
        bars = []
        drum_bars = []
        bar_idxs = librosa.time_to_samples(downbeats, sr=self.sr)

        for bar in range(len(downbeats) - 1):
            bars.append(audio[bar_idxs[bar] : bar_idxs[bar + 1]])

            if data["drum_audio"] is not None:
                drum_bars.append(data["drum_audio"][bar_idxs[bar] : bar_idxs[bar + 1]])

        data["bars"] = bars

        # process drums
        if verbose:
            print(f" - processing drums")

        trig = []
        for bar in drum_bars:
            hi_filtered = self.highpass(bar)
            lo_filtered = self.lowpass(bar)

            t = MusicProcessor.trig_grid(hi_filtered, lo_filtered, length=48)
            trig.append(t)

        data["trig"] = trig

        if verbose:
            print(" - done")

        return data

    @staticmethod
    def processBeats(audio_path: str) -> np.array:
        """Returns times of downbeats (last bar not guaranteed full)."""
        proc = DBNDownBeatTrackingProcessor(4, fps=100, transition_lambda=100)
        act = RNNDownBeatProcessor()(audio_path)

        beats = proc(act)
        beats = beats[np.where(beats[:, 1] == 1)[0][0] :]  # start from first downbeat
        beats = beats[
            : np.where(beats[:, 1] == 1)[0][-1] + 1
        ]  # until last first downbeat

        downbeats = beats[np.where(beats[:, 1] == 1)][:, 0]

        return downbeats

    def highpass(self, y: np.array) -> np.array:
        return scipy.signal.filtfilt(*self.hi_coefs, y)

    def lowpass(self, y: np.array) -> np.array:
        return scipy.signal.filtfilt(*self.lo_coefs, y)

    @staticmethod
    def compress(y: np.array, level: float = 0.5) -> np.array:
        """Basic compression to normalise the RMS"""
        rms = librosa.feature.rms(y, frame_length=512, hop_length=8)
        mod = level / rms.max()
        return y * mod

    @staticmethod
    def env_onsets(
        y: np.array, 
        grid_size: int = 48, 
        compress: bool = False, 
        prominence: float = 0.2,
        distance: int = 5,
    ) -> np.array:
        """Returns the indices of a given grid size for estimated trigger times."""

        if compress:
            y = librosa.mu_compress(y, 255) / 255

        env = np.max(librosa.util.frame(np.abs(y), 1024, 512), axis=0)
        delta = np.maximum(0, np.diff(env, prepend=0))
        del_peaks = scipy.signal.find_peaks(
            np.concatenate([[0], delta]), 
            prominence=prominence, 
            distance=distance,
        )[0]

        p = del_peaks / len(env)

        idxs = np.round(p * grid_size).astype("int")
        idxs = idxs[np.where(idxs < grid_size)]

        return idxs

    @staticmethod
    def trig_grid(*channels, length: int = 48, **kwargs) -> np.array:
        """Return the estimated beat grid"""
        grid = np.zeros((len(channels), length))

        for i, y in enumerate(channels):
            onsets = MusicProcessor.env_onsets(y, length, **kwargs)
            grid[i][onsets] = 1.0

        return grid
