
import os
import re
import json
import shutil
import subprocess
import traceback
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT = Path("/content/drive/MyDrive/AI_Forensic_Project")
OUTPUT_ROOT = PROJECT / "outputs" / "forensicdna" / "runs"
ABR_MODEL_DIR = PROJECT / "outputs" / "forensicdna" / "abr_files"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

import sys

for folder in [
    PROJECT / "visual_forensics",
    PROJECT / "audio_forensics",
    PROJECT / "biological_sync",
    PROJECT / "abr"
]:
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import visual_forensics
import audio_classifier
import abr_features
import sync_pipeline


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def safe_json(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def extract_audio(video_path, audio_path):
    command = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000",
        "-acodec", "pcm_s16le", str(audio_path)
    ]

    result = subprocess.run(
        command, capture_output=True, text=True
    )

    if result.returncode != 0 or not audio_path.exists():
        raise RuntimeError(
            "Audio extraction failed: " + result.stderr[-1000:]
        )

    return audio_path


def run_module(name, function):
    try:
        result = function()
        return {"status": "completed", "result": result}
    except Exception as error:
        return {
            "status": "failed",
            "error": str(error),
            "traceback": traceback.format_exc()
        }


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def generate_forensic_report(video_path):

    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_id = re.sub(r"[^a-zA-Z0-9_-]", "_", video_path.stem)
    run_id = f"{video_id}_{timestamp}"

    run_dir = OUTPUT_ROOT / run_id

    folders = {
        "visual": run_dir / "visual",
        "audio": run_dir / "audio",
        "abr": run_dir / "abr",
        "synchronization": run_dir / "synchronization"
    }

    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    print(f"\nStarting DeepGenome analysis: {video_path.name}")
    print(f"Output folder: {run_dir}")

    evidence = {
        "project": "DeepGenome",
        "video_id": run_id,
        "video_name": video_path.name,
        "video_path": str(video_path),
        "analysis_date": datetime.now().isoformat(),
        "modalities": {},
        "fusion": {
            "status": "not_trained",
            "final_verdict": None,
            "human_review_required": True
        }
    }

    # ----------------------------------------------
    # 1. AUDIO EXTRACTION
    # ----------------------------------------------

    audio_path = folders["audio"] / f"{video_id}_audio.wav"

    audio_extraction = run_module(
        "audio_extraction",
        lambda: extract_audio(video_path, audio_path)
    )

    evidence["audio_extraction"] = {
        "status": audio_extraction["status"],
        "error": audio_extraction.get("error")
    }

    # ----------------------------------------------
    # 2. VISUAL FORENSICS
    # ----------------------------------------------

    print("\n[1/4] Running visual forensics...")

    def visual_analysis():
        model = visual_forensics.load_visual_model()
        result = visual_forensics.predict_visual(
            str(video_path), model=model, threshold=0.32
        )

        with open(folders["visual"] / "visual_evidence.json", "w") as f:
            json.dump(result, f, indent=4, default=safe_json)

        return result

    visual_output = run_module("visual", visual_analysis)
    evidence["modalities"]["visual"] = {
        "status": visual_output["status"],
        "result": visual_output.get("result"),
        "error": visual_output.get("error")
    }

    # ----------------------------------------------
    # 3. AUDIO FORENSICS
    # ----------------------------------------------

    print("\n[2/4] Running audio forensics...")

    def audio_analysis():
        if not audio_path.exists():
            raise RuntimeError("No extracted audio available.")

        result = audio_classifier.predict_audio(str(audio_path))

        with open(folders["audio"] / "audio_evidence.json", "w") as f:
            json.dump(result, f, indent=4, default=safe_json)

        return result

    audio_output = run_module("audio", audio_analysis)
    evidence["modalities"]["audio"] = {
        "status": audio_output["status"],
        "result": audio_output.get("result"),
        "error": audio_output.get("error")
    }

    # ----------------------------------------------
    # 4. AUTHENTIC BEHAVIOUR RECONSTRUCTION
    # ----------------------------------------------

    print("\n[3/4] Running ABR analysis...")

    def abr_analysis():
        feature_df = abr_features.extract_abr_features(
            str(video_path), sample_every_n_frames=3
        )

        feature_df.to_csv(
            folders["abr"] / "abr_features.csv", index=False
        )

        sequences = abr_features.create_abr_sequences(
            feature_df, sequence_length=30
        )

        if len(sequences) == 0:
            raise ValueError(
                "Insufficient detected face frames for ABR sequences."
            )

        scaler = joblib.load(ABR_MODEL_DIR / "abr_scaler.pkl")
        model = load_model(
            ABR_MODEL_DIR / "abr_lstm_autoencoder_realval.keras"
        )

        n, steps, features = sequences.shape

        scaled = scaler.transform(
            sequences.reshape(-1, features)
        ).reshape(n, steps, features)

        reconstructed = model.predict(scaled, verbose=0)

        errors = np.mean(
            np.square(scaled - reconstructed), axis=(1, 2)
        )

        result = {
            "status": "completed",
            "detected_feature_frames": int(len(feature_df)),
            "sequences_analyzed": int(len(sequences)),
            "mean_reconstruction_error": float(np.mean(errors)),
            "sequence_errors": errors.tolist(),
            "interpretation": (
                "Experimental reconstruction anomaly evidence only; "
                "not a standalone real/fake classification."
            )
        }

        pd.DataFrame({
            "sequence": range(len(errors)),
            "reconstruction_error": errors
        }).to_csv(
            folders["abr"] / "abr_reconstruction_errors.csv",
            index=False
        )

        return result

    abr_output = run_module("abr", abr_analysis)
    evidence["modalities"]["abr"] = {
        "status": abr_output["status"],
        "result": abr_output.get("result"),
        "error": abr_output.get("error")
    }

    # ----------------------------------------------
    # 5. AUDIO-VISUAL SYNCHRONIZATION
    # ----------------------------------------------

    print("\n[4/4] Running synchronization analysis...")

    def synchronization_analysis():
        result = sync_pipeline.analyze_video_synchronization(
            str(video_path)
        )

        result["mouth_features"].to_csv(
            folders["synchronization"] / "mouth_features.csv",
            index=False
        )

        result["audio_activity"].to_csv(
            folders["synchronization"] / "audio_activity.csv",
            index=False
        )

        sync_result = result["synchronization"]
        quality = result["quality_checks"]

        # Save only JSON-compatible summary values.
        summary = {
            "synchronization": sync_result,
            "quality_checks": quality,
            "method": "Mouth aperture and audio RMS cross-correlation",
            "limitation": (
                "RMS energy is an audio activity proxy, not speech-specific "
                "voice activity detection."
            )
        }

        return summary

    sync_output = run_module("synchronization", synchronization_analysis)

    evidence["modalities"]["synchronization"] = {
        "status": sync_output["status"],
        "result": sync_output.get("result"),
        "error": sync_output.get("error")
    }

    # ----------------------------------------------
    # 6. SAVE CONSOLIDATED EVIDENCE
    # ----------------------------------------------

    evidence["available_modalities"] = [
        name for name, item in evidence["modalities"].items()
        if item["status"] == "completed"
    ]

    evidence["missing_modalities"] = [
        name for name, item in evidence["modalities"].items()
        if item["status"] != "completed"
    ]

    evidence["interpretation_limitations"] = [
        "Model predictions are estimates, not independent proof.",
        "ABR reconstruction error is not a standalone detector.",
        "Synchronization mismatch may have ordinary explanations.",
        "The multimodal fusion classifier has not been trained or validated.",
        "No overall authenticity verdict is generated."
    ]

    json_path = run_dir / "forensicdna.json"

    with open(json_path, "w") as f:
        json.dump(evidence, f, indent=4, default=safe_json)

    # ----------------------------------------------
    # 7. GENERATE HTML REPORT
    # ----------------------------------------------

    def status_text(name):
        item = evidence["modalities"][name]
        if item["status"] == "completed":
            return "Completed"
        return "Failed: " + str(item.get("error", "Unknown error"))

    visual_result = evidence["modalities"]["visual"].get("result") or {}
    audio_result = evidence["modalities"]["audio"].get("result") or {}
    abr_result = evidence["modalities"]["abr"].get("result") or {}
    sync_result = evidence["modalities"]["synchronization"].get("result") or {}

    def display(value):
        return str(value) if value is not None else "Unavailable"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="UTF-8">
    <title>DeepGenome Report - {video_path.name}</title>
    <style>
    body {{ font-family: Arial, sans-serif; margin: 40px; color: #222; }}
    h1, h2 {{ color: #183153; }}
    table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
    th, td {{ border: 1px solid #ccc; padding: 10px; text-align: left; }}
    th {{ background: #edf2f7; }}
    .note {{ background: #f3f4f6; padding: 14px; }}
    </style>
    </head>
    <body>

    <h1>DeepGenome Forensic Analysis Report</h1>
    <p><b>Video:</b> {video_path.name}</p>
    <p><b>Analysis ID:</b> {run_id}</p>
    <p><b>Date:</b> {evidence['analysis_date']}</p>

    <h2>1. Modality Status</h2>
    <table>
    <tr><th>Module</th><th>Status</th></tr>
    <tr><td>Visual Forensics</td><td>{status_text('visual')}</td></tr>
    <tr><td>Audio Forensics</td><td>{status_text('audio')}</td></tr>
    <tr><td>Authentic Behaviour Reconstruction</td><td>{status_text('abr')}</td></tr>
    <tr><td>Biological Synchronization</td><td>{status_text('synchronization')}</td></tr>
    </table>

    <h2>2. Visual Forensics</h2>
    <p><b>Prediction:</b> {display(visual_result.get('predicted_label'))}</p>
    <p><b>Fake probability:</b> {display(visual_result.get('fake_probability'))}</p>
    <p><b>Frames analyzed:</b> {display(visual_result.get('frames_analyzed'))}</p>

    <h2>3. Audio Forensics</h2>
    <p><b>Prediction:</b> {display(audio_result.get('prediction'))}</p>
    <p><b>Confidence:</b> {display(audio_result.get('confidence'))}</p>
    <p><b>Probabilities:</b> {display(audio_result.get('probabilities'))}</p>

    <h2>4. Authentic Behaviour Reconstruction</h2>
    <p><b>Feature frames:</b> {display(abr_result.get('detected_feature_frames'))}</p>
    <p><b>Sequences analyzed:</b> {display(abr_result.get('sequences_analyzed'))}</p>
    <p><b>Mean reconstruction error:</b> {display(abr_result.get('mean_reconstruction_error'))}</p>
    <p>{display(abr_result.get('interpretation'))}</p>

    <h2>5. Biological Synchronization</h2>
    <p><b>Analysis:</b> {display(sync_result.get('synchronization'))}</p>
    <p><b>Quality checks:</b> {display(sync_result.get('quality_checks'))}</p>
    <p>{display(sync_result.get('limitation'))}</p>

    <h2>6. Fusion and Final Assessment</h2>
    <p><b>Fusion status:</b> Not trained or validated</p>
    <p><b>Overall verdict:</b> Not available</p>
    <p>Individual module outputs must be interpreted separately. Human review is required.</p>

    <h2>7. Limitations</h2>
    <div class="note">
    <ul>
    {''.join('<li>' + item + '</li>' for item in evidence['interpretation_limitations'])}
    </ul>
    </div>

    <p><b>Available modalities:</b> {', '.join(evidence['available_modalities']) or 'None'}</p>
    <p><b>Missing modalities:</b> {', '.join(evidence['missing_modalities']) or 'None'}</p>

    <p>Generated by DeepGenome research prototype.</p>
    </body>
    </html>
    """

    report_path = run_dir / "report.html"
    report_path.write_text(html, encoding="utf-8")

    print("\n======================================")
    print("DEEPGENOME ANALYSIS FINISHED")
    print("======================================")
    print("Run folder:", run_dir)
    print("JSON evidence:", json_path)
    print("HTML report:", report_path)
    print("Available modules:", evidence["available_modalities"])
    print("Missing modules:", evidence["missing_modalities"])

    return {
        "run_id": run_id,
        "output_folder": str(run_dir),
        "json_path": str(json_path),
        "report_path": str(report_path),
        "evidence": evidence
    }
