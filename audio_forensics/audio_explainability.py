
import os
import glob
import numpy as np
import pandas as pd
import shap

from audio_features import extract_audio_features
from audio_classifier import model, feature_columns


def explain_audio(
    audio_path,
    background_real_dir="/content/drive/MyDrive/AI_Forensic_Project/data/audio/real",
    background_fake_dir="/content/drive/MyDrive/AI_Forensic_Project/data/audio/fake",
    samples_per_class=10,
    nsamples=100,
    max_display=10,
    show_plot=True
):
    """
    Generate a SHAP explanation for an individual audio prediction.

    Explains the model's Fake Audio probability.
    """

    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # 1. Collect background audio files
    real_files = sorted(glob.glob(os.path.join(background_real_dir, "*.wav")))
    fake_files = sorted(glob.glob(os.path.join(background_fake_dir, "*.wav")))

    if len(real_files) < samples_per_class or len(fake_files) < samples_per_class:
        raise ValueError("Not enough real or fake audio files for background data.")

    background_files = (
        real_files[:samples_per_class] +
        fake_files[:samples_per_class]
    )

    # 2. Extract background features
    background_data = pd.concat(
        [extract_audio_features(f) for f in background_files],
        ignore_index=True
    )

    background_data = background_data[feature_columns]

    # 3. Extract features from the selected audio
    test_features = extract_audio_features(audio_path)
    test_features = test_features[feature_columns]

    # 4. Prediction function: Fake Audio probability
    def predict_fake_probability(data):
        data = pd.DataFrame(data, columns=feature_columns)
        return model.predict_proba(data)[:, 1]

    # 5. Create SHAP explainer
    explainer = shap.KernelExplainer(
        predict_fake_probability,
        background_data
    )

    # 6. Calculate SHAP values
    shap_values = explainer.shap_values(
        test_features,
        nsamples=nsamples
    )

    shap_values = np.asarray(shap_values).reshape(-1)
    base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    # 7. Prepare feature contribution table
    explanation_table = pd.DataFrame({
        "Feature": feature_columns,
        "Feature Value": test_features.iloc[0].values,
        "SHAP Value": shap_values
    })

    explanation_table["Absolute SHAP"] = explanation_table["SHAP Value"].abs()

    explanation_table = explanation_table.sort_values(
        "Absolute SHAP",
        ascending=False
    ).reset_index(drop=True)

    # 8. Get model prediction
    prediction = model.predict(test_features)[0]
    probabilities = model.predict_proba(test_features)[0]

    result = {
        "audio_file": os.path.basename(audio_path),
        "prediction": "Fake Audio" if prediction == 1 else "Real Audio",
        "confidence": float(max(probabilities)),
        "probabilities": {
            "Real Audio": float(probabilities[0]),
            "Fake Audio": float(probabilities[1])
        },
        "base_value": base_value,
        "shap_values": shap_values,
        "feature_values": test_features.iloc[0].values,
        "top_features": explanation_table.head(max_display),
        "explanation_table": explanation_table
    }

    # 9. Display SHAP waterfall plot
    if show_plot:
        shap_explanation = shap.Explanation(
            values=shap_values,
            base_values=base_value,
            data=test_features.iloc[0].values,
            feature_names=feature_columns
        )

        shap.plots.waterfall(
            shap_explanation,
            max_display=max_display
        )

    return result
