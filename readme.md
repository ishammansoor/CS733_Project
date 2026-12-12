# CS 733 Final Project: Knowing When to Speak

This project compares audio only, transcript only, and combined approaches to determine when an AI agent should speak or remain silent in multi-party conversations.

## Requirements

The following instructions assume that a Python environment is already set up.

The following packages are required:

- pandas
- numpy
- scikit-learn
- librosa
- soundfile
- torch
- silero-vad
- sentence-transformers
- huggingface-hub
- jupyter

To install these packages, run:

```bash
pip install -r requirements.txt
```

or 

```bash
pip install pandas numpy scikit-learn librosa soundfile torch silero-vad sentence-transformers huggingface-hub jupyter
```

The Python standard library modules json, random, re, and
pathlib are also used.

## Dataset

The dataset used in this project is Duplex-MPE:

https://huggingface.co/datasets/ChengqianMa/Duplex-MPE

A subset of 100 conversation pairs is downloaded and processed
in the data processing notebook. The dataset and generated
features are stored in the `data/duplex_mpe` directory.

## Running the Code

The project contains three Jupyter notebooks:

- `data_processing.ipynb`: Dataset downloading, preprocessing, labeling, and creation of training, validation, and test sets.
- `feature_extraction.ipynb`: Extraction of acoustic, lexical, speaker related, and addressing features.
- `model_training.ipynb`: Model training, evaluation, feature ablation, and data leakage verification.

After installing the required packages, run the notebooks in the order listed above.

Once all notebooks have been completed, the model performance, classification reports, confusion matrices, and ablation results will be displayed in the model training notebook.