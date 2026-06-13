# BirdCLEF Audio Classification

This project was developed for the BirdCLEF competition.

The objective is to identify bird species from audio recordings.

## Approach

* Converted audio recordings into Mel spectrograms using Librosa.
* Precomputed spectrograms for faster training.
* Applied data augmentation during training.
* Trained a deep learning model using PyTorch.
* Evaluated performance using the BirdCLEF competition leaderboard.

## Results

* Final leaderboard score: 0.78091

## Repository Contents

* `precomputation.py` – Audio preprocessing and spectrogram generation.
* `model_3_data_augmentation.ipynb` – Model training and experimentation notebook.
* Model weights of the trained model.

## Future Improvements

This repository is currently a research and experimentation project. The codebase will be refactored into a more modular structure in future updates.
