import os
import sys
import pickle as pkl
from typing import Tuple, List

import numpy as np

import torch
import torch.nn.functional as F
from sklearn.neighbors import KDTree

import librosa

from utils import env_sample, mix_sample
from models import LinearVAE, SampleRNN, SimpleNetwork

from note_utils import make_note_sequence

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("computing on", device)


class DefaultFIFOQueue:
    def __init__(self, *items):
        self.queue = list(items)
        self._default = None

        if len(items) > 0:
            self._default = items[-1]

    def __len__(self):
        return len(self.queue)

    def __getitem__(self, i):
        if len(self.queue) > 0:
            return self.queue[i]
        return self._default

    def __str__(self):
        return str(self.queue) + f" (Default: {self._default})"

    def __repr__(self):
        return self.__str__()

    def pop(self):
        if len(self.queue) == 0:
            return self._default

        x = self.queue.pop(0)
        self._default = x
        return x

    def add(self, *items):
        self.queue.extend(items)
        if len(items) > 0:
            self._default = items[-1]

    def clear(self):
        self.queue = []
        self._default = None


class DrumGenerator:
    """
    Drum Generator

    Parameters
    ---------
    sample_embedding_model : str
        Path to the sample embedding model parameters.
    beat_embedding_model : str
        Path to the beat embedding model parameters.
    sample_embeddings_data : str
        Path to the sample embeddings data file.
    root : str
        Path to prepend to all paths. Default "./".
    bpm : float (optional)
        Beats per minute. Defualt 120.
    device : string, torch.device
        Device for PyTorch tensors. Defualt "cpu".
    """

    def __init__(
        self,
        sample_embedding_model: str,
        beat_embedding_model: str,
        sample_embeddings_data: str,
        root: str = "./",
        bpm: int = 120,
        threshold: float = 0.2,
        device: str = "cpu",
    ):

        self.bpm = bpm
        self.threshold = threshold
        self.device = device

        # sample model
        sample_embedding_params = torch.load(
            os.path.join(root, sample_embedding_model),
            map_location=device,
        )

        self.embedding_model = LinearVAE(
            **sample_embedding_params["model_parameters"]
        ).to(device)
        self.embedding_model.load_state_dict(
            sample_embedding_params["model_state_dict"]
        )
        self.embedding_model.eval()
        self.embedding_model.requires_grad_(False)

        # beat model
        beat_model_data = torch.load(
            os.path.join(root, beat_embedding_model),
            map_location=device,
        )
        self.beat_model = LinearVAE(**beat_model_data["model_params"]).to(device)
        self.beat_model.load_state_dict(beat_model_data["model_state_dict"])
        self.beat_model.eval()
        self.beat_model.requires_grad_(False)

        self.beat_embed_dist = beat_model_data["embedding_dist"]
        self.beat_size = beat_model_data["beat_size"]

        # data
        with open(os.path.join(root, sample_embeddings_data), "rb") as f:
            data = pkl.load(f)
            self.fns = data["fns"]
            self.sample_embeddings = data["embeddings"]

        self._audio_cache = dict()
        self.drum_class_names = sorted(self.fns.keys())

        self._computeSampleDistributions()
        self.initStates()

    def initStates(self):
        """
        Queues work as FIFO:
            [Z_0, Z_1, Z_2, ...]
        but the final element is readded to the end, so that the queue
        repeats the final item until another item is added.
        """

        self.bar_num = 0
        self.ZQueues = dict()
        self.ZQueues["beat"] = DefaultFIFOQueue(self.getRandomLatent("beat"))
        for class_ in self.sample_embeddings.keys():
            self.ZQueues[class_] = DefaultFIFOQueue(self.getRandomLatent(class_))

    def _computeSampleDistributions(self):
        self.sample_dists = dict()
        self.kd_trees = dict()
        for class_, em in self.sample_embeddings.items():
            dist = {
                "mean": em.mean(axis=0).detach().cpu().numpy(),
                "std": em.std(axis=0).detach().cpu().numpy(),
            }
            tree = KDTree(em.detach().cpu().numpy(), leaf_size=2)
            self.sample_dists[class_] = dist
            self.kd_trees[class_] = tree

    def getRandomLatent(self, class_) -> torch.Tensor:
        """
        Parameters
        ----------
        class_ : str
            Name of drum class, or "beat" for beat distribution.

        Returns
        -------
        Z : torch.Tensor
            Randomly drawn vector.
        """

        if class_ in self.sample_dists:
            dist = self.sample_dists[class_]
        elif class_ == "beat":
            dist = self.beat_embed_dist
        else:
            raise ValueError(f"class_ {class_} not recognised")

        Z = torch.normal(
            torch.tensor(dist["mean"]),
            torch.tensor(dist["std"]),
        ).to(self.device)

        return Z

    def getBeat(self, Z: torch.Tensor = None) -> np.ndarray:
        """
        Parameters
        ----------
        Z : torch.Tensor (optional)
            Decode latent space vector Z. If `None`, pop Z from queue.

        Returns
        -------
        beat : np.ndarray
            Beat grid.
        """
        if Z is None:
            Z = self.ZQueues["beat"].pop()

        beat = self.beat_model.decode(Z).reshape(self.beat_size).cpu().detach().numpy()
        beat = np.clip(beat, 0, 1)

        return beat

    def embedBeat(self, beat: np.ndarray) -> torch.Tensor:
        """
        Parameters
        ----------
        beat : np.ndarray

        Returns
        -------
        Z : torch.Tensor
        """
        Z = self.beat_model.encode(
            torch.from_numpy(beat).flatten().to(self.device)
        ).detach()

        return Z

    def getDrumSample(self, class_: str, Z: torch.Tensor = None) -> Tuple[int, str]:
        """
        Parameters
        ----------
        class_ : str
            Drum sample class.
        Z : torch.Tensor (optional)
            Latent position to get sample from. If `None`, pop Z from queue.

        Returns
        -------
        i : int
            Index of sample is `class_` filenames.
        fn : str
            Sample filename.
        """

        if Z is None:
            Z = self.ZQueues[class_].pop()

        i = self.kd_trees[class_].query(
            Z.cpu().numpy().reshape(1, -1), return_distance=False
        )[0][0]
        return i, self.fns[class_][i]

    def thresholdBeat(self, beat: np.ndarray, threshold: float = None) -> np.ndarray:
        if threshold is None:
            threshold = self.threshold
        return np.copy(beat) * (beat > threshold)

    def setThreshold(self, threshold: float):
        self.threshold = min(max(threshold, 0.0), 1.0)

    def setBPM(self, bpm: float):
        self.bpm = bpm

    def generateBar(self, beat_Z: torch.Tensor = None, samples_Z: dict = None) -> Tuple:
        beat = self.getBeat(Z=beat_Z)

        samples = []
        for class_ in self.drum_class_names:
            if samples_Z and class_ in samples_Z:
                Z = samples_Z[class_]
            else:
                Z = None

            samples.append(self.getDrumSample(class_, Z)[1])

        return beat, samples

    def makeDrumTrack(
        self,
        beat: np.ndarray,
        samples: list,
        threshold: float = None,
        solo: int = None,
        bpm: float = None,
        sr: int = 44100,
    ) -> np.ndarray:
        """
        Parameters
        ----------
        beat : np.ndarray
        samples : list
        threshold : float (optional)
            Defualt None.
        solo : int (optional)
            If not `None`, then only make samples of `solo`. Default None.
        bpm : float (optional)
            If `None`, use current BPM. Default None.
        sr : int (optional)
            Sample rate. Default 44100.

        Returns
        -------
        y_drums : np.ndarray
        """

        if len(samples) != beat.shape[0]:
            raise ValueError(
                f"length of `samples` ({len(samples)}) not equal to number\
            of drum tracks in `beat` ({beat.shape[0]})"
            )

        if bpm is None:
            bpm = self.bpm

        if threshold is None:
            threshold = self.threshold

        length = 4 * (60 / bpm)
        y_drums = np.zeros(int(sr * length))
        step = int((len(y_drums)) / self.beat_size[1])

        for i in range(beat.shape[0]):
            if solo is not None and i != solo:
                continue

            for j in range(beat.shape[1]):
                if beat[i, j] < threshold:
                    continue

                fn = samples[i]
                if fn in self._audio_cache:
                    s_y = self._audio_cache[fn]
                else:
                    s_y, _ = librosa.load(samples[i], sr=sr)
                    self._audio_cache[fn] = s_y

                y_drums = mix_sample(y_drums, s_y, step * j, amp=beat[i, j])

        y_drums = env_sample(y_drums)
        return y_drums

    def addToZQueue(self, *args, name: str):
        self.ZQueues[name].add(*args)

    def to(self, device: str):
        self.device = device
        self.embedding_model.to(device)
        self.beat_model.to(device)


class SynthGenerator:
    """
    Parameters
    ----------

    sample_selector_model : str
    synth_trig_model : str
    sample_embedding_data : str
    synth_selector_dist : str
    synth_trig_dist : str
    bpm : float
    threshold : float
    device : str

    """

    def __init__(
        self,
        sample_selector_model: str,
        synth_trig_model: str,
        sample_embedding_data: str,
        synth_selector_dist: str,
        synth_trig_dist: str,
        root: str = "./",
        bpm: float = 120,
        threshold: float = 0.5,
        device: str = "cpu",
    ):

        self.bpm = bpm
        self.threshold = threshold
        self.device = device

        # synth sample selector model
        synth_sample_model_params = torch.load(
            os.path.join(root, sample_selector_model),
            map_location=device,
        )
        self.synth_sample_model = SampleRNN(
            **synth_sample_model_params["model_parameters"],
        ).to(device)
        self.synth_sample_model.load_state_dict(
            synth_sample_model_params["model_state_dict"]
        )
        self.synth_sample_model.eval()
        self.synth_sample_model.requires_grad_(False)

        # synth trig model
        trig_embedding_params = torch.load(
            os.path.join(root, synth_trig_model),
            map_location=device,
        )

        self.trig_model = LinearVAE(
            **trig_embedding_params["model_parameters"],
        ).to(device)
        self.trig_model.load_state_dict(trig_embedding_params["model_state_dict"])
        self.trig_model.eval()
        self.trig_model.requires_grad_(False)

        # sample data
        with open(os.path.join(root, sample_embedding_data), "rb") as f:
            data = pkl.load(f)
            self.fns = data["fns"]["synth_samples"]
            self.sample_embeddings = data["embeddings"]

        self._audio_cache = dict()
        self._computeSampleDistributions()

        with open(os.path.join(root, synth_selector_dist), "rb") as f:
            synth_dist = pkl.load(f)
            self.sample_dists["synth"] = synth_dist

        with open(os.path.join(root, synth_trig_dist), "rb") as f:
            trig_dist = pkl.load(f)
            self.sample_dists["trig"] = trig_dist

        self.initStates()

    def initStates(self):
        self.bar_num = 0
        self.ZQueues = dict()
        self.ZQueues["synth"] = DefaultFIFOQueue(self.getRandomLatent("synth"))
        self.ZQueues["trig"] = DefaultFIFOQueue(self.getRandomLatent("trig"))

    def _computeSampleDistributions(self):
        self.sample_dists = dict()
        self.kd_trees = dict()
        for class_, em in self.sample_embeddings.items():
            try:
                em = em.detach().cpu().numpy()
            except AttributeError:
                pass
            dist = {
                "mean": em.mean(0),
                "std": em.std(0),
            }
            tree = KDTree(em, leaf_size=2)
            self.sample_dists[class_] = dist
            self.kd_trees[class_] = tree

    def getRandomLatent(self, class_) -> torch.Tensor:
        if class_ in self.sample_dists:
            dist = self.sample_dists[class_]
        else:
            raise ValueError(
                f"class {class_} not recognised (avaliable: {list(self.sample_dists.keys())})"
            )

        Z = torch.normal(
            torch.tensor(dist["mean"]),
            torch.tensor(dist["std"]),
        ).to(self.device)

        return Z

    def getTrig(self, Z: torch.Tensor = None) -> np.ndarray:
        if Z is None:
            Z = self.ZQueues["trig"].pop()

        trig = self.trig_model.decode(Z).detach().cpu().numpy()
        trig = np.clip(trig, 0, 1)
        trig = (trig > self.threshold).astype(float)

        return trig

    def embedTrig(self, trig: np.ndarray) -> torch.Tensor:
        Z = self.trig_model.encode(
            torch.from_numpy(trig).type(torch.float).to(self.device)
        ).detach()

        return Z

    def setBPM(self, bpm: float):
        self.bpm = bpm

    def predictSamples(self, trig: np.ndarray, Z: torch.Tensor = None) -> List:
        pos = torch.nn.functional.one_hot(
            torch.from_numpy(np.where(trig > self.threshold)[0]),
            16,
        ).to(self.device)

        if Z is None:
            Z = self.ZQueues["synth"].pop()

        pred = (
            self.synth_sample_model.decode(
                pos, torch.tile(Z, [len(pos), 1]).to(self.device)
            )
            .detach()
            .cpu()
            .numpy()
        )

        pred_idxs = self.kd_trees["synth_samples"].query(pred, return_distance=False)
        pred_fns = [self.fns[i[0]] for i in pred_idxs]

        return pred_fns

    def generateBar(
        self, trig_Z: torch.Tensor = None, samples_Z: torch.Tensor = None
    ) -> Tuple:
        trig = self.getTrig(trig_Z)
        pred_fns = self.predictSamples(trig, samples_Z)

        return trig.tolist(), pred_fns

    def makeSynthTrack(
        self,
        trig: np.ndarray,
        pred_fns: list,
        threshold: float = None,
        bpm: float = None,
        sr: int = 44100,
    ) -> np.ndarray:
        """
        Parameters
        ----------
        trig : np.ndarray
        pred_fns : list
        threshold : float
        bpm : float
        sr : int

        Returns
        -------
        y_track : np.ndarray
        """

        if bpm is None:
            bpm = self.bpm

        if threshold is None:
            threshold = self.threshold

        y_length = int(sr * 4 * (60 / bpm))
        y_step = int(y_length / 16)
        y_track = np.zeros(y_length)

        grid_idxs = np.where(trig > threshold)[0]
        lengths = np.diff(grid_idxs, append=16)

        for i, l, fn in zip(grid_idxs, lengths, pred_fns):
            y_sample, _ = librosa.load(fn, sr=sr)
            y_track = mix_sample(y_track, y_sample[: y_step * l], i * y_step)

        y_track = env_sample(y_track)

        return y_track

    def addToZQueue(self, *args, name: str):
        self.ZQueues[name].add(*args)

    def to(self, device: str):
        self.device = device
        self.synth_sample_model.to(device)
        self.trig_model.to(device)


class BasslineGenerator:
    def __init__(
        self,
        bassline_generator_path: str,
        root: str = "./",
        threshold: float = 0.2,
        device: str = "cpu",
    ):

        self.device = device
        self.threshold = threshold

        gen_model_params = torch.load(
            os.path.join(root, bassline_generator_path),
            map_location=device,
        )
        self.generator = SimpleNetwork(
            **gen_model_params["model_parameters"],
        ).to(device)
        self.generator.load_state_dict(gen_model_params["model_state_dict"])
        self.generator.eval()
        self.generator.requires_grad_(False)

        self.ZQueues = dict()
        self.ZQueues["notes"] = DefaultFIFOQueue(self.getRandomLatent())

    def generateBassline(self, Z: torch.Tensor = None) -> List:
        if Z is None:
            Z = self.ZQueues["notes"].pop()
        elif Z == "random":
            Z = self.getRandomLatent(1)

        y = self.generator(Z).reshape(-1, 16, 12).cpu().numpy()
        seq = make_note_sequence(y[-1] * 0.5 + 0.5, threshold=self.threshold)

        return seq

    def to(self, device):
        self.device = device
        self.generator.to(device)

    def getRandomLatent(self, n=1, **kwargs) -> torch.Tensor:
        Z = self.generator.init_latent(n)
        return Z

    def addToZQueue(self, *args, name: str):
        self.ZQueues[name].add(*args)


class MelodyGenerator:
    def __init__(
        self,
        melody_generator_path: str,
        sample_embedder_path: str,
        sample_embedding_data: str,
        root: str = "./",
        threshold: float = 0.2,
        device: str = "cpu",
    ):

        self.device = device
        self.threshold = threshold

        gen_model_params = torch.load(
            os.path.join(root, melody_generator_path),
            map_location=device,
        )

        self.generator = SimpleNetwork(
            **gen_model_params["model_parameters"],
        ).to(device)

        self.generator.load_state_dict(gen_model_params["model_state_dict"])
        self.generator.eval()
        self.generator.requires_grad_(False)

        sample_embedder_params = torch.load(
            os.path.join(root, sample_embedder_path),
            map_location=device,
        )
        self.sample_embedding_model = LinearVAE(
            **sample_embedder_params["model_parameters"],
        )

        with open(os.path.join(root, sample_embedding_data), "rb") as f:
            self.sample_embedding_data = pkl.load(f)

        self.ZQueues = dict()
        self.ZQueues["notes"] = DefaultFIFOQueue(
            self.getRandomLatent("notes"),
        )
        self.ZQueues["sample"] = DefaultFIFOQueue(
            self.getRandomLatent("sample"),
        )

        embeddings = self.sample_embedding_data["embeddings"]["synth_samples"]
        self.kd_tree = KDTree(embeddings, leaf_size=2)

    def generateMelody(self, Z: torch.Tensor = None) -> List:
        if Z is None:
            Z = self.ZQueues["notes"].pop()
        elif Z == "random":
            Z = self.getRandomLatent("notes", n=1)

        y = self.generator(Z).reshape(-1, 16, 12).cpu().numpy()
        seq = make_note_sequence(y[-1] * 0.5 + 0.5, threshold=self.threshold)

        return seq

    def getSample(self, Z: torch.Tensor = None) -> Tuple:
        if Z is None:
            Z = self.getRandomLatent("sample")

        pred_idx = self.kd_tree.query(
            Z.detach().cpu().numpy().reshape(1, -1),
            return_distance=False,
        )[0][0]

        fp = self.sample_embedding_data["fns"]["synth_samples"][pred_idx]
        fn = os.path.split(fp)[-1]
        tonics = self.sample_embedding_data["fns"]["samples_tonics"]
        if fn in tonics:
            tonic = tonics[fn]
        else:
            print(f"Could not find {fn} in sample_tonics data")
            tonic = 0

        return fp, tonic

    def to(self, device):
        self.device = device
        self.generator.to(device)

    def getRandomLatent(
        self,
        class_: str,
        n: int = 1,
        **kwargs,
    ) -> torch.Tensor:
        if class_ == "notes":
            Z = self.generator.init_latent(n)
        else:
            dist = self.sample_embedding_data["embeddings"]["dist"]
            Z = torch.normal(
                torch.tensor(dist["mean"]),
                torch.tensor(dist["std"]),
            ).to(self.device)

        return Z

    def addToZQueue(self, *args, name: str):
        self.ZQueues[name].add(*args)


#### DEPRECIATED BELOW ####
class DrumGeneratorOLD:
    def __init__(
        self,
        beat_gen_model: LinearVAE,
        sample_models: list,
        sample_embeddings: torch.Tensor,
        sample_fns: list,
        distributions: dict = None,
    ):

        """
        Combined algorithm to generate drum audio.

        Parameters
        ----------
        beat_gen_model : LinearVAE
            Model to prdoce beat grids.
        sample_models : List[LinearVAE]
            List of models for predicting samples, one for each track of the drum grid.
        sample_embeddings : torch.tensor
            Pre-embedded audio samples.
        sample_fns : List[str]
            List of audio sample filepaths. Must align with `samples_embeddings`.
        distributions : Dict[str, tuple]
            Dictionary of distribution parameters.
        """

        print("- Depreciated -")

        self.beat_gen_model = beat_gen_model
        self.sample_models = sample_models

        self.sample_embeddings = sample_embeddings
        self.sample_fns = sample_fns

        self.distributions = distributions

        self.init_kdtree()

    def init_kdtree(self):
        """Constructs a KD-Tree from sample embeddings to compute distances. Must be
        called if self.sample_embeddings is ever updated."""

        self.kdt = KDTree(self.sample_embeddings, metric="euclidean")

    def draw_distribution(self, dist_name: str) -> torch.tensor:
        """Draw from one of the named Gaussian distributions.

        Parameters
        ----------
        dist_name : str
            Name of distribution. Location and scale must be specified in
            self.distributions.

        Returns
        -------
        sample : torch.tensor
            Sample from distribution.
        """

        return torch.tensor(
            np.random.normal(*self.distributions[dist_name]), dtype=torch.float
        )

    def predict_beat_grid(self, grid_vec: np.array = None) -> torch.tensor:
        """Predict a beat grid from a"""

        if grid_vec is None:
            if self.distributions is None:
                raise ValueError("neither `grid_vec` nor `distributions` specified")
            grid_vec = self.draw_distribution("beat")

        beat_grid_pred = self.beat_gen_model.decode(grid_vec).detach().numpy()

        if len(grid_vec.shape) == 3:
            beat_grid_pred = beat_grid_pred.reshape(-1, 2, 48)
        else:
            beat_grid_pred = beat_grid_pred.reshape(2, 48)

        beat_grid = (beat_grid_pred > 0.5).astype(int)

        return beat_grid

    def predict_sample_embeddings(self, grid, channel=None, vector=None):
        if len(grid.shape) == 1 and channel is None:
            raise ValueError("`channel` must be specified if `grid` is one dimensional")

        if vector is None:
            vector = self.draw_distribution(f"sample_{channel}")

        pos = self._make_one_hot_grid(grid > 0.5)
        pred = (
            self.sample_models[channel]
            .decode(pos, torch.tile(vector, [len(pos), 1]))
            .detach()
        )

        return pred

    def get_sample_fns(self, em_pred: torch.tensor, verbose: bool = False) -> Tuple:
        idxs = []
        if len(em_pred) == 0:
            return [], []

        if verbose:
            dist, idxs = self.kdt.query(em_pred, return_distance=True, k=1)
            print()
            for d, i in zip(dist, idxs):
                print(f"{d[0]:.2f} : {self.sample_fns[i[0]]}")

        else:
            idxs = self.kdt.query(em_pred, return_distance=False)

        sample_fns = [self.sample_fns[i[0]] for i in idxs]
        return idxs[:, 0], sample_fns

    def generate_bar(
        self,
        grid: np.array = None,
        sample_vecs: list = None,
        verbose: bool = False,
        return_all_data: bool = False,
        **audio_kwargs,
    ) -> tuple:
        """
        Generate a full bar of audio.

        Parameters
        ----------
        grid : np.array (optional)
            Beat grid to use. If not provided, generates one.
        sample_vecs : list[np.array] (optional)
            A list of latent vectors used by the sample predictor models. If not
            provided, generates them.
        verbose : bool (optional)
            Print information as it generates. Default False.
        return_all_data : bool (optional)
            Return a dictionary of data. Default False.
        **audio_kwargs : dict (optional)
            Additional keywords passed to `DrumGenerator.make_audio`.

        Returns
        -------
        grid : np.array
            The beat grid that was used.
        sample_vecs : list[np.array]
            The sample prediction seed vectors used.
        y_drum : np.array
            Mixed audio generated by the model.
        """

        if grid is None:
            grid = self.predict_beat_grid()

        if sample_vecs is None:
            sample_vecs = [
                self.draw_distribution(f"sample_{channel}")
                for channel in range(len(self.sample_models))
            ]

        sample_predictions = [
            self.predict_sample_embeddings(g, i, v)
            for i, (g, v) in enumerate(zip(grid, sample_vecs))
        ]

        sample_pred_data = [
            self.get_sample_fns(pred, verbose=verbose) for pred in sample_predictions
        ]

        sample_idxs = [d[0] for d in sample_pred_data]
        sample_fns = [d[1] for d in sample_pred_data]

        if verbose:
            print(sample_fns)

        y_drum = self.make_audio(grid, sample_fns, verbose=verbose, **audio_kwargs)

        if return_all_data:
            return {
                "grid": grid,
                "sample_vecs": sample_vecs,
                "y_drum": y_drum,
                "sample_predictions": sample_predictions,
                "sample_fns": sample_fns,
                "sample_idxs": sample_idxs,
            }

        return grid, sample_vecs, y_drum

    def make_audio(
        self,
        grid: np.array,
        sample_fns: list,
        bpm: float = 120,
        sr: int = 44100,
        normalise: bool = True,
        verbose: bool = False,
    ) -> np.array:
        assert len(grid) == len(sample_fns)

        y_length = int(sr * 4 * (60 / bpm))
        step = y_length / 48
        y_drum = np.zeros(y_length)

        for channel, fns in enumerate(sample_fns):
            y_drum = mix_samples(
                y_drum,
                grid[channel],
                fns,
                step,
                sr,
                verbose,
            )

        y_drum = env_sample(y_drum)

        if normalise:
            # make sure data is not silent
            if (np.abs(y_drum) < 0.1).all():
                # print("cannot normalise quiet audio")
                pass
            else:
                y_drum /= np.max(np.abs(y_drum))

        return y_drum

    @staticmethod
    def _make_one_hot_grid(grid):
        return F.one_hot(torch.tensor(np.where(grid > 0.5)[0]), num_classes=len(grid))


def load_drum_generator(
    model_dir: str = "",
    sample_features_fp: str = "./sample_features.pkl",
) -> DrumGenerator:

    """
    Convenience function to return the full drum generator model from the folder of
    saved models.

    Parameters
    ----------
    model_dir : str (optional)
        Directory of saved model parameters.
    sample_features_fp : str (optional)
        File path to `sample_features.pkl`, the file that contains the tuple of
        samples feature tensors and corresponding list of sample file names.

    Returns
    -------
    dg : DrumGenerator
        Loaded drum generator ready for use.
    """

    print("Loading sample features")
    with open(sample_features_fp, "rb") as f:
        feature_tensors, all_sample_names = pkl.load(f)

    print("Loading sample embedding model")
    sample_embedding_params = torch.load(
        os.path.join(model_dir, "samples_embedding.pt"),
        map_location=device,
    )

    sample_embedder = LinearVAE(**sample_embedding_params["model_parameters"])
    sample_embedder.load_state_dict(sample_embedding_params["model_state_dict"])
    sample_embedder.eval()
    sample_embedder.requires_grad_(False)

    sample_embeddings = sample_embedder.encode(feature_tensors).detach()

    print("Loading beat grid generator")
    beat_generator_params = torch.load(
        os.path.join(model_dir, "beat_generator.pt"),
        map_location=device,
    )

    with open(os.path.join(model_dir, "beat_embed_dist.pkl"), "rb") as f:
        beat_dist = pkl.load(f)

    beat_model = LinearVAE(**beat_generator_params["model_params"])
    beat_model.load_state_dict(beat_generator_params["model_state_dict"])
    beat_model.eval()
    beat_model.requires_grad_(False)

    print("Loading sample selector models")
    lo_selector_params = torch.load(
        os.path.join(model_dir, "lo_sample_selector.pt"),
        map_location=device,
    )
    hi_selector_params = torch.load(
        os.path.join(model_dir, "hi_sample_selector.pt"),
        map_location=device,
    )

    with open(os.path.join(model_dir, "sample_select_dist.pkl"), "rb") as f:
        sample_dist = pkl.load(f)

    lo_model = SampleRNN(**lo_selector_params["model_params"])
    lo_model.load_state_dict(lo_selector_params["model_state_dict"])
    lo_model.eval()

    hi_model = SampleRNN(**hi_selector_params["model_params"])
    hi_model.load_state_dict(hi_selector_params["model_state_dict"])
    hi_model.eval()

    print("Initialising DrumGenerator")
    dg = DrumGenerator(
        beat_model,
        [hi_model, lo_model],
        sample_embeddings,
        all_sample_names,
        {
            "beat": (beat_dist["mean"], beat_dist["std"]),
            "sample_0": (sample_dist["hi_mean"], sample_dist["hi_std"]),
            "sample_1": (sample_dist["lo_mean"], sample_dist["lo_std"]),
        },
    )

    return dg


def main():
    pass


if __name__ == "__main__":
    main()
