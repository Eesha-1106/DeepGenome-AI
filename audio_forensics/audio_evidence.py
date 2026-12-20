
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import shap


def save_audio_evidence(
    explanation_result,
    output_dir="/content/drive/MyDrive/AI_Forensic_Project/outputs/audio_evidence"
):
    """
    Save audio prediction, extracted features, SHAP contributions,
    and waterfall visualization.
    """

    os.makedirs(output_dir, exist_ok=True)

    # 1. Generate output filenames
    audio_name = os.path.splitext(
        explanation_result["audio_file"]
    )[0]

    json_path = os.path.join(
        output_dir, f"{audio_name}_evidence.json"
    )

    png_path = os.path.join(
        output_dir, f"{audio_name}_shap.png"
    )

    # 2. Get all feature values and SHAP contributions
    feature_table = explanation_result["explanation_table"]

    features = {
        row["Feature"]: float(row["Feature Value"])
        for _, row in feature_table.iterrows()
    }

    shap_contributions = {
        row["Feature"]: float(row["SHAP Value"])
        for _, row in feature_table.iterrows()
    }

    # 3. Prepare top influential features
    top_features = []

    for _, row in explanation_result["top_features"].iterrows():
        top_features.append({
            "feature": row["Feature"],
            "feature_value": float(row["Feature Value"]),
            "shap_value": float(row["SHAP Value"])
        })

    # 4. Build structured JSON evidence
    evidence = {
        "audio_file": explanation_result["audio_file"],
        "module": "Audio Forensics",
        "model": "SVM with StandardScaler",
        "prediction": explanation_result["prediction"],
        "confidence": float(explanation_result["confidence"]),

        "probabilities": {
            "real_audio": float(
                explanation_result["probabilities"]["Real Audio"]
            ),
            "fake_audio": float(
                explanation_result["probabilities"]["Fake Audio"]
            )
        },

        "features": features,

        "explainability": {
            "method": "SHAP KernelExplainer",
            "explained_class": "Fake Audio probability",
            "baseline_fake_probability": float(
                explanation_result["base_value"]
            ),
            "shap_contributions": shap_contributions,
            "top_influential_features": top_features
        },

        "interpretation_note": (
            "SHAP values explain the model's prediction relative "
            "to its background data. They are not independent "
            "proof of audio authenticity or manipulation."
        )
    }

    # 5. Save JSON file
    with open(json_path, "w") as file:
        json.dump(evidence, file, indent=4)

    # 6. Recreate and save SHAP waterfall plot
    shap_explanation = shap.Explanation(
        values=np.asarray(
            explanation_result["shap_values"]
        ),
        base_values=float(
            explanation_result["base_value"]
        ),
        data=np.asarray(
            explanation_result["feature_values"]
        ),
        feature_names=list(feature_table["Feature"])
    )

    shap.plots.waterfall(
        shap_explanation,
        max_display=10,
        show=False
    )

    plt.savefig(
        png_path,
        bbox_inches="tight",
        dpi=300
    )

    plt.close()

    print("Audio evidence saved successfully!")
    print("JSON:", json_path)
    print("SHAP plot:", png_path)

    return {
        "json_path": json_path,
        "plot_path": png_path
    }
