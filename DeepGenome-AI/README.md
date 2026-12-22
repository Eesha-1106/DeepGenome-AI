# DeepGenome

DeepGenome checks a video for face and voice deepfakes and writes a forensic report.
The report shows what was found, when it appears in the video, and how far the result
can be trusted.

> A result is a screening clue, not proof. A trained person should review it.

## Status

| Part | Model | Code | Trained result |
|---|---|---|---|
| Visual | CLIP ViT-L/14 (EfficientNet-B0 baseline) | Ready | Not yet |
| Behaviour (ABR) | Masked Transformer autoencoder | Ready | Not yet |
| Report | HTML and JSON | Ready | n/a |
| Voice | SVM on 34 sound features | Ready | Accuracy to be added |
| Lip-sync | Mouth opening and loudness correlation | Ready | Needs no training |
| Overall verdict | Fixed written rules | Ready | Not a trained model |
| ForensicDNA fusion | Calibrated logistic regression | Planned | n/a |

Fully AI-generated videos (text-to-video) are out of scope.

## Install

Needs Python 3.10 or newer.

```bash
git clone https://github.com/Eesha-1106/DeepGenome-AI
cd DeepGenome-AI
pip install -e ".[dev]"
pytest
```

## Analyse a video

The easiest way is `notebooks/DeepGenome_Report.ipynb` on Google Colab. On your own computer,
install `ffmpeg`, put `visual.pt`, `abr.pt` and `svm_audio.pkl` in `models/`, then run:

```bash
deepgenome analyze video.mp4
```

This writes `report.html` and `evidence.json` to `reports/`. The first two minutes are
analysed unless you change `--max-seconds`. A check without a
model is skipped, and the report says so. The voice model is a pickle file, which can run
code when opened, so only use one you trust.

## Train the models

Training runs on Kaggle's GPUs. Run the notebooks in order:

1. `notebooks/1_prepare_data.ipynb`: find faces and save crops and movement
2. `notebooks/2_train_visual.ipynb`: train and test the visual model
3. `notebooks/3_train_abr.ipynb`: train and test ABR

Every step is also a command. See `deepgenome --help`.

## How it works

**Visual.** The model sees a real face and a fake made from the same video, side by side,
with the same random blur, compression and lighting changes. It therefore has to learn the
manipulation, not the person or the camera. Only CLIP's layer norms and a final linear
layer are trained.

**ABR.** MediaPipe turns each frame into 51 expression values and 3 head angles. Parts of
each 2.6-second window are hidden, and the model fills them in. It trains only on real
videos, so large errors mark movement that is unusual for a real face.

**Voice.** An SVM scores the whole recording and each four-second stretch, using MFCC,
spectral, zero-crossing and loudness features.

**Lip-sync.** The mouth's opening is compared with the loudness of the sound. Trying many time
shifts always finds some correlation, so the match must also beat 95% of trials where the
sound was moved out of place on purpose.

**Overall verdict**

1. A face or voice score of 75% or more: *likely manipulated*.
2. A hidden face, a partly suspicious video, a score between 25% and 75%, or lips that do not
   follow the sound: *inconclusive*.
3. Anything else: *no strong signs of manipulation*.

ABR is supporting evidence and never changes the verdict.

**Fair testing**

- A fake shows two people. Both always stay in the same split, so no test face appears in
  training.
- Celeb-DF v2 is only used for testing, never for training.
- Confidence intervals resample people, not videos.
- FaceForensics++'s `DeepFakeDetection` folder is left out because the real footage of its
  actors is not included.

## Results

No results yet. Add the numbers from `results/*.json` after training, including the weak
ones.

## Data and licences

The videos are not in this repository. FaceForensics++ and Celeb-DF have their own terms
of use, which also apply to copies on Kaggle. Do not upload the videos or face crops.

## References

- Rössler et al., *FaceForensics++*, ICCV 2019
- Li et al., *Celeb-DF*, CVPR 2020
- Radford et al., *CLIP*, ICML 2021
- Yermakov et al., *Deepfake Detection that Generalizes Across Benchmarks*, WACV 2026
