# Data: Music

Collect music related data as training examples of beat structure, sample choices, song structure etc.

1. Add music into SOURCES folder.
2. Separate music into PROCESSED folder using `python ../COMMON_UTILS/separate_folder.py .SOURCES/<name> ./PROCESSED/<name>`
3. Process drums with `python ./process_drums.py ./PROCESSED/<name>`.



## Folder Structure
```
PROCESSED/
	<collection>/
		<track_name>/
			BASS/
    			bass.wav
			DRUMS/
				SAMPLES/
					BD/
						BD_00.wav
						...
					SD/
					HH/
				TRACKS/
					bd.wav
					sd.wav
					hh.wav
				drum_grids.pkl
				grid_thumbnail.png
			OTHER/
			VOCALS/
			drums.wav
			downbeats.csv
			source.wav
			other.wav
			vocals.wav
```



## Processed files
```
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
```

