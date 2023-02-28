import numpy as np

import librosa


def ADEnv(sr, attack=0.01, release=1.0, start=1.0, end=0.0, power=0.5):
    env = np.zeros(librosa.time_to_samples(attack+release, sr=sr))
    
    l_a = librosa.time_to_samples(attack, sr=sr)
    env[:l_a] = np.power(np.linspace(0, 1, l_a), power)
    l_d = len(env) - l_a
    env[l_a:] = np.power(np.linspace(1, 0, l_d), power)
    env = env*(start-end) + end
    
    return env


def DEnv(sr, start=5, decay=0.01, end=0.25, length=1.0, power=2):
    '''
    Hockey-stick envelope: Linear (or polynomial if `power` != 1) from 
    `start` to `end` in `decay` time, and hold until `length`.
    '''
    d = librosa.time_to_samples(decay, sr=sr)
    env = np.ones(librosa.time_to_samples(length, sr=sr)) * end
    env[:d] = np.power(np.linspace(1, 0, d), power)*(start-end) + end
    
    return env


def envelope_audio(y, sr, env_func, **kwargs):
    env = env_func(sr, **kwargs)
    
    length = min(len(env), len(y))
    
    y_enved = np.copy(y[:length]) * env[:length]
    
    return y_enved


def getTimeCurve(env, start=0):
    '''
    Get time steps to interpolate audio with `env` playback speed.
    '''
    t = [start]

    for dt in env:
        t.append(t[-1] + dt)
        
    return np.array(t)