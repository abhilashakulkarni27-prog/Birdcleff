import pandas as pd
import torch as pt
import numpy as np 
import librosa
import os
from concurrent.futures import ProcessPoolExecutor
train_csv=pd.read_csv("//home//abhilash-a-kulkarni//Desktop//Birdcliff+//train.csv")
train_df = train_csv[['primary_label', 'secondary_labels', 'filename']]
BASE_PATH = r"//home//abhilash-a-kulkarni//Desktop//Birdcliff+"

def extract_ogg(file_name):
    folder_name, ogg_file_name = file_name.split('/')
    return os.path.join(BASE_PATH, "train_audio", folder_name, ogg_file_name)

def windows(audio_array):

    L=[]

    if len(audio_array) < 16000:
        return L

    elif len(audio_array) <= 32000*5:

        n = 32000*5

        pad_length = n - len(audio_array)

        audio_array = np.pad(audio_array, (0, pad_length))

        L.append(audio_array)

        return L

    else:

        n = 32000*5

        x = len(audio_array)

        t = 0

        while(x//n != 0):

            L.append(audio_array[t:t+n])

            t += n

            x -= n

        if t < len(audio_array):

            chunk = audio_array[t:]

            pad_length = n - len(chunk)

            chunk = np.pad(chunk, (0, pad_length))

            L.append(chunk)

        return L
    
def audio_to_spectrogram(audio_array, sample_rate=32000, n_mels=128, hop_length=512):
    mel_spec = librosa.feature.melspectrogram(
        y=audio_array,
        sr=sample_rate,
        n_mels=n_mels,
        hop_length=hop_length,
        n_fft=2048,
        fmin=0,
        fmax=sample_rate // 2
    )
    spectrogram = librosa.power_to_db(mel_spec, ref=np.max)
    spectrogram = spectrogram.astype(np.float32)
    spectrogram = np.expand_dims(spectrogram, axis=0)
    return spectrogram

def extract(file_name):

    L = []

    path = extract_ogg(file_name)

    audio_array, sample_rate = librosa.load(path, sr=32000)

    parts = windows(audio_array)

    for part in parts:

        if len(part) >= 2048:

            spec = audio_to_spectrogram(part, sample_rate)

            L.append(spec)

    if len(L) == 0:
        return None

    return np.stack(L)

def process_file(file_name):

    spectrograms = extract(file_name)

    if spectrograms is None:
        return

    save_name = (
    os.path.basename(file_name)
    .replace(".ogg", ".npy")
    )
    save_path = os.path.join(
    "//home//abhilash-a-kulkarni//Desktop//Birdcliff+//spectrograms",
    save_name
    )

    np.save(
    save_path,
    spectrograms
    )

if __name__ == "__main__":

    all_files = train_df['filename'].tolist()

    with ProcessPoolExecutor(
        max_workers=8
    ) as executor:

        list(
            executor.map(
                process_file,
                all_files
            )
        )
