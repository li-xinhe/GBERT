# GBERT training code for the JJPS revision

This folder contains the training script for the XLM-R-large version of GBERT
used in the revised manuscript submitted to the *Japanese Journal of Political Science*.

## Files

- `train.py`: model definition, training (seed 42, five epochs, AdamW, learning rate 2e-5,
  weight decay 0.01, effective batch size 256), validation-based checkpoint selection, and
  final test evaluation.
- `requirements.txt`: package versions used for training (PyTorch 1.13.1, Transformers 4.24.0).

## Input data

`train.py` expects a `data/` folder containing:

- `xlmr_ids.npy`, `xlmr_lengths.npy`: XLM-R tokenization of the 1,901,346 quasi-sentences
  (padded or truncated to 128 tokens)
- `features.npz`: standardized macro inputs, country and year identifiers, and labels
- `train_indices.npy`, `validation_indices.npy`, `election_test_indices.npy`: the
  country–year-grouped partition (1,718,442 / 95,269 / 87,635 observations)

These files are derived from the Manifesto Project Corpus and are not included here.
The manifesto data are distributed by the Manifesto Project subject to its terms of use.

## Usage

```
pip install -r requirements.txt
python train.py --cache data --backbone xlm-roberta-large --out run
```

A CUDA GPU is required. Training takes about 14 hours on an NVIDIA RTX A6000.

## Notes

- Local file paths have been replaced so that the pretrained backbone can be downloaded from Hugging Face.
- Training code for the country–year control and the text-only model, evaluation scripts,
  and the remaining replication materials will be added before publication.
