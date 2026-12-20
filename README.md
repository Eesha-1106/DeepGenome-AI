# DeepGenome – Multimodal Deepfake Forensic Framework

**DeepGenome** is an AI-powered multimodal forensic framework designed to identify and analyse potentially manipulated digital media by integrating visual deepfake detection, audio spoof analysis, Authentic Behaviour Reconstruction (ABR), audio-visual synchronization, and structured forensic evidence fusion.

Unlike conventional deepfake detection approaches that primarily focus on visual artefacts, DeepGenome proposes a comprehensive approach that examines multiple sources of evidence to provide more interpretable and reliable forensic analysis.

---

## Project Overview

The increasing accessibility of generative AI technologies has made it easier to create highly realistic manipulated images, videos, and audio. These technologies introduce significant challenges to digital media authenticity and forensic investigation.

DeepGenome addresses these challenges through a modular multimodal architecture that independently analyses visual, audio, behavioural, and synchronization characteristics before combining the available evidence into a structured forensic representation called **ForensicDNA**.

The framework aims to provide:
- Multimodal deepfake analysis.
- Detection of visual and audio manipulation.
- Temporal facial behaviour consistency analysis.
- Audio-visual synchronization assessment.
- Explainable and timestamped forensic evidence.
- Uncertainty-aware forensic reporting.

## Proposed Architecture

DeepGenome consists of five major components:

### 1. Visual Deepfake Detection
- Analyses sampled facial frames from video.
- Uses transfer learning with EfficientNet-B0.
- Identifies potential facial manipulation artefacts.
- Generates frame-level and video-level manipulation scores.

### 2. Audio Spoof Detection
- Converts audio signals into Log-Mel Spectrograms.
- Uses a Convolutional Neural Network (CNN) for audio classification.
- Analyses speech to identify bona fide and spoofed audio.
- Generates audio spoof probability scores.

### 3. Authentic Behaviour Reconstruction (ABR)
- Extracts facial landmarks, head-pose estimates, and expression-related geometric features.
- Models temporal facial behaviour using an autoencoder or recurrent sequence model.
- Analyses reconstruction residuals to identify behavioural inconsistencies.
- Treats residuals as anomaly evidence rather than definitive proof of manipulation.

### 4. Audio-Visual Synchronization
- Extracts mouth-motion activity from facial landmarks or lip-region features.
- Extracts speech activity from audio.
- Evaluates temporal correspondence using lag-aware similarity or cross-correlation.
- Identifies potential audio-visual synchronization inconsistencies.

### 5. ForensicDNA Evidence Fusion
- Combines outputs from the individual analysis modules.
- Uses Logistic Regression as the initial interpretable fusion baseline.
- Incorporates modality scores, timestamps, and quality indicators.
- Handles missing modalities explicitly.
- Produces structured, uncertainty-aware forensic evidence.

---

## Technologies and Tools

| Category | Proposed Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch / TensorFlow |
| Computer Vision | OpenCV |
| Face Analysis | Facial Landmark Detection |
| Visual Detection | EfficientNet-B0 |
| Audio Processing | Librosa |
| Audio Representation | Log-Mel Spectrograms |
| Audio Classification | CNN |
| Behaviour Reconstruction | Autoencoder / RNN |
| Evidence Fusion | Logistic Regression |
| Data Analysis | NumPy, Pandas, Scikit-learn |
| Visualization | Matplotlib, Seaborn |

*The technologies listed represent the proposed implementation stack and may evolve during development.*

## Datasets

The framework is designed for evaluation using established public datasets.

| Dataset | Purpose |
|---|---|
| FaceForensics++ | Visual deepfake detection |
| Celeb-DF v2 | Cross-dataset visual generalization |
| DFDC | Large-scale visual deepfake detection |
| DeeperForensics-1.0 | Robustness evaluation |
| ASVspoof 2021 DF | Audio spoof and deepfake speech detection |
| FakeAVCeleb	| Multimodal audio-video deepfake detection |

**Important:** Visual deepfake datasets do not automatically provide audio-spoof ground truth. Audio classification will therefore use datasets with explicit bona fide/spoof labels. Audio-visual synchronization experiments require suitable paired audio-video material.

## Proposed Workflow

1. Input an audio-video file.
2. Perform video and audio preprocessing.
3. Extract facial frames, facial landmarks, and audio features.
4. Execute independent visual and audio analysis.
5. Perform Authentic Behaviour Reconstruction.
6. Evaluate audio-visual synchronization.
7. Combine available evidence using ForensicDNA fusion.
8. Generate a structured forensic report with timestamps, scores, and uncertainty indicators.

## Evaluation Metrics

The proposed framework will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Equal Error Rate (EER) for audio spoof detection
- Confusion Matrix
- Temporal Localization Metrics (where annotations are available)

Additional experiments will investigate cross-dataset generalization, robustness, and modality-wise ablation.

## Current Development Status

**Research proposal and implementation-ready architecture.**

The current research draft defines the architecture, research objectives, datasets, and experimental evaluation strategy. Implementation and quantitative evaluation are ongoing or planned.

| Component | Status |
|---|---|
| Research architecture | Defined |
| Dataset identification | Completed |
| Visual detection pipeline | Planned |
| Audio spoof detection | Planned |
| ABR module | Proposed |
| Audio-visual synchronization | Proposed |
| ForensicDNA fusion | Proposed |
| Forensic report generation | Planned |
| Experimental evaluation | Pending |

*Performance metrics will be reported only after actual experiments and held-out testing.*

## Future Scope

- Improve detection across unseen deepfake generation techniques.
- Enhance temporal behavioural analysis.
- Develop more robust audio-visual synchronization methods.
- Improve uncertainty estimation and model calibration.
- Extend cross-dataset evaluation.
- Develop an interactive forensic analysis interface.
- Explore real-world media forensic applications.

## References

1. Dolhansky et al., "The DeepFake Detection Challenge (DFDC) Dataset," 2020.
2. Rössler et al., "FaceForensics++: Learning to Detect Manipulated Facial Images," ICCV, 2019.
3. Li et al., "Celeb-DF: A Large-Scale Challenging Dataset for DeepFake Forensics," CVPR, 2020.
4. Jiang et al., "DeeperForensics-1.0: A Large-Scale Dataset for Real-World Face Forgery Detection," CVPR, 2020.
5. Liu et al., "ASVspoof 2021: Towards Spoofed and Deepfake Speech Detection in the Wild," 2023.

---

**DeepGenome – Exploring the Digital DNA of Synthetic Media.** 
