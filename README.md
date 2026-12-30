# Plant Disease Aid

## Deep-learning plant health screening with an explainable, botanical UI

[![Open hosted demo](https://img.shields.io/badge/Hosted%20UI-Open%20Streamlit-197565?logo=streamlit&logoColor=white)](https://leaflens-plant-disease-screening.streamlit.app)

Plant Disease Aid is a Streamlit screening aid for educational plant-health review. It accepts one clear leaf image, predicts one of 15 supported crop classes when approved local model assets are configured, and displays a Grad-CAM attention overlay. It is not a confirmed diagnosis and does not provide pesticide products, dosages, or treatment prescriptions.

The public repository intentionally ships the complete interface and source code without the trained checkpoint, dataset, private images, manifests, or evaluation artifacts. Consequently, the hosted demo currently provides a complete model-unavailable experience and generates no public predictions.

## Hosted interface

Open the [public Streamlit UI](https://leaflens-plant-disease-screening.streamlit.app). It demonstrates the light botanical product experience, upload preview flow, Guide section, Supported Classes section, privacy notices, and honest unavailable-model state.

## Application Preview

### Public hosted interface

![Plant Disease Aid home interface](assets/screenshots/home-hosted.png)

![Upload and image preview workflow](assets/screenshots/upload-hosted.png)

![Model-unavailable state](assets/screenshots/model-unavailable-hosted.png)

![Mobile responsive layout](assets/screenshots/mobile-hosted.png)

Additional hosted views: [Guide](assets/screenshots/guide-hosted.png) and [Supported Classes](assets/screenshots/supported-classes-hosted.png).

The screenshots are public UI evidence only. They do not prove prediction correctness, production readiness, or mobile-device behavior.

## Local Verified Inference

The following screenshots were captured from the private local application with approved model assets configured. They demonstrate the full inference and Grad-CAM workflow.

The public hosted demo currently provides the interface only because redistribution permission for the trained checkpoint and related assets is unresolved.

![Local model-ready application](assets/screenshots/local/local-model-ready.png)

![Local prediction result](assets/screenshots/local/local-prediction-result.png)

![Local Grad-CAM comparison](assets/screenshots/local/local-gradcam-comparison.png)

![Local upload workflow](assets/screenshots/local/local-upload-workflow.png)

![Supported plant classes](assets/screenshots/local/local-supported-classes.png)

These screenshots are visual evidence of the private local application. They do not prove that the public hosted application currently performs predictions, production readiness, or confirmed diagnosis.

## Product workflow

1. Open the local or hosted interface.
2. Upload one clear JPG, PNG, or WEBP leaf image.
3. Review the preview and safe file metadata.
4. In an approved local model environment, run screening.
5. Review the predicted class, confidence score, class index, and Grad-CAM overlay.
6. Compare visible symptoms with trusted agricultural or extension resources and consult a qualified expert before acting.

When the public model is unavailable, the upload preview remains available but screening is disabled. No prediction, confidence value, or Grad-CAM image is fabricated.

## Supported classes

The stable register contains 15 classes:

1. Pepper bell — Bacterial spot
2. Pepper bell — healthy
3. Potato — Early blight
4. Potato — Late blight
5. Potato — healthy
6. Tomato — Bacterial spot
7. Tomato — Early blight
8. Tomato — Late blight
9. Tomato — Leaf Mold
10. Tomato — Septoria leaf spot
11. Tomato — Spider mites / Two-spotted spider mite
12. Tomato — Target Spot
13. Tomato — Tomato Yellow Leaf Curl Virus
14. Tomato — Tomato mosaic virus
15. Tomato — healthy

## Model and explainability

The verified private run uses MobileNetV2 with a 224×224 input and MobileNetV2 preprocessing applied once outside the saved model. The recorded transfer-learning run initialized the base with ImageNet weights and kept the pretrained base frozen during the recorded training stage. Grad-CAM discovers the nested MobileNetV2 base and uses its final convolutional layer, recorded as `Conv_1` for the verified model.

The public copy excludes the checkpoint, stable label mapping, artifact hashes, dataset, manifests, private images, training logs, and evaluation outputs. Model and ImageNet-related redistribution terms must be reviewed before any checkpoint is published.

## Interface design

- Light botanical palette with teal, leaf green, sage, cream, sand, terracotta, and charcoal text.
- Original leaf-based product mark; no Gemini, Google, sparkle, or four-point-star branding.
- Responsive header and mobile-first layout with no intentional horizontal overflow.
- Full model-unavailable state that keeps upload, Guide, Classes, privacy, and safety guidance visible.
- In-memory upload handling; uploads are not intentionally persisted by the app.

## Technology

- Python
- TensorFlow / Keras
- MobileNetV2 with ImageNet initialization
- Streamlit
- NumPy and Pillow
- Matplotlib for Grad-CAM rendering
- `unittest` and pytest-compatible test modules

## Repository layout

```text
app/
  streamlit_app.py             # Streamlit UI and unavailable-model state
  inference.py                 # Verified model, mapping, preprocessing, Grad-CAM integration
  ui/styles.css                # Public botanical presentation layer
  tests/                       # Public presentation checks
docs/
  public_model_unavailable_mode.md
  public-release-notes.md
reports/
  phase11_2_public_ui_verification.md
  phase12_portfolio_verification.md
assets/screenshots/            # Public UI screenshots only
```

## Local installation and run

Create a Python environment, then install the public requirements:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

The source-only public copy starts without model assets and reports that the model is unavailable. It must not be treated as an inference release until permitted local assets are obtained lawfully and configured explicitly.

For a permitted private model bundle outside this repository, configure paths without editing source files:

```bash
export PLANT_DISEASE_CHECKPOINT=/absolute/path/to/best_model.keras
export PLANT_DISEASE_LABEL_MAPPING=/absolute/path/to/label_mapping.csv
export PLANT_DISEASE_ARTIFACT_HASHES=/absolute/path/to/artifact_hashes.json
python -m streamlit run app/streamlit_app.py
```

The app also supports `PLANT_DISEASE_PROJECT_ROOT` and `PLANT_DISEASE_MAX_UPLOAD_MB` as documented environment overrides. Do not commit credentials, secrets, private absolute paths, or binary model assets.

## Testing

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m compileall app
python -m unittest discover -s app/tests -p 'test_*.py' -v
python -m pytest -q
```

The public checks cover compilation, presentation, responsive CSS guards, branding, safety text, and model-unavailable behavior. Full checkpoint prediction and Grad-CAM regression require the excluded, lawfully obtained model bundle, mapping, artifact hashes, and compatible private fixtures.

## Dataset, licensing, and privacy

The research workflow used a PlantVillage-derived dataset and ImageNet initialization. The dataset, archive, private images, manifests, checkpoints, training logs, and generated evaluation outputs are not distributed here. Dataset, pretrained-weight, dependency, and source-code licenses must be verified independently before redistribution. This repository does not grant rights to excluded assets.

The app is designed for local processing. Uploaded images are decoded in memory and are not intentionally persisted by the application. Do not upload personal, confidential, or otherwise restricted images to an environment you do not control.

## Responsible use and known limits

- The classifier is closed-set and always chooses one supported class, even for an unrelated plant or unfamiliar condition.
- Confidence is an uncalibrated model score, not proof of correctness or an out-of-scope detector.
- Grad-CAM is coarse, model-specific, and not proof of causal reasoning.
- Controlled PlantVillage-derived performance does not establish performance on real farm photographs.
- Near-duplicate or related plant captures may still cross dataset splits.
- The public source-only copy cannot perform model inference until permitted assets are supplied.
- Treat every output as an educational screening signal; consult a qualified agricultural expert before treatment decisions.

## Future work

- Resolve and document model/checkpoint redistribution rights before enabling public prediction.
- Add calibrated confidence and out-of-scope detection.
- Evaluate on diverse, real-world field photographs.
- Improve plant-instance separation and duplicate-aware validation.
- Provide an explicit, documented model-download workflow after approval.

## Author

Project author: [purans07](https://github.com/purans07)
