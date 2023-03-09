import numpy as np
import librosa

def features(y, sr=44100, n_fft=2048):
    if len(y) < n_fft:
        y = np.concatenate([y, np.zeros(n_fft - len(y))])
        
    S = np.abs(librosa.stft(y, n_fft=n_fft))
    rms = librosa.feature.rms(y=y)[0]
    mass = np.where(rms > 0.02*rms.max())[0]
    
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr, n_fft=n_fft)[:, mass]
    contrast_mean = np.mean(contrast, axis=1)
    contrast_std = np.std(contrast, axis=1)
    
    flatness = librosa.feature.spectral_flatness(S=S, n_fft=n_fft)[:, mass]
    flatness_mean = np.mean(flatness, axis=1)
    flatness_std = np.std(flatness, axis=1)
    
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr, n_fft=n_fft)[:, mass]
    centroid_mean = np.mean(centroid, axis=1)
    centroid_std = np.std(centroid, axis=1)
    
    rolloff_15 = librosa.feature.spectral_rolloff(S=S, sr=sr, n_fft=n_fft, roll_percent=0.15)[:, mass]
    rolloff_85 = librosa.feature.spectral_rolloff(S=S, sr=sr, n_fft=n_fft, roll_percent=0.85)[:, mass]
    rolloff_15_mean = np.mean(rolloff_15, axis=1)
    rolloff_85_mean = np.mean(rolloff_85, axis=1)
    
    zcr = librosa.feature.zero_crossing_rate(y=y)[:, mass]
    zcr_mean = np.mean(zcr, axis=1)
    
    duration = np.expand_dims(np.log(len(mass)), 0)
    
    frequency_spectrogram_data = librosa.amplitude_to_db(
        librosa.magphase(librosa.stft(y=y, n_ffts=15 + 1))[0], ref=np.max
    )
    avg_bands = np.array([float(x) for x in np.mean(
        frequency_spectrogram_data, axis=1)])
    
    return np.concatenate([
        contrast_mean, contrast_std, 
        flatness_mean, flatness_std, 
        centroid_mean, centroid_std,
        rolloff_15_mean, rolloff_85_mean,
        zcr_mean, duration, avg_bands,
    ])