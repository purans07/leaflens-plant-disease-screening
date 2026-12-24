# Plant Disease Aid

## LeafLens — Deep Learning-Based Plant Disease Screening with Explainable AI

Plant Disease Aid is a local Streamlit application for educational plant-health screening. **Plant Disease Aid** is the user-facing product name; **LeafLens** is the project identity.

The application accepts one clear leaf image, returns a prediction within its supported class register, and displays a Grad-CAM attention overlay. It is a screening aid, not a confirmed diagnosis, and it does not provide pesticide products, dosages, or treatment prescriptions.

## Features

- Warm, light botanical Streamlit interface with responsive mobile layout.
- Explicit upload and screening workflow.
- MobileNetV2-based 15-class classifier integration.
- Model confidence, class index, and responsible-use guidance.
- Grad-CAM visual explanation using the model's `Conv_1` convolutional layer.
- In-memory upload handling; uploads are not intentionally persisted by the app.
- Local tests for the presentation layer and, when private model/data assets are available, inference regression tests.

## Screenshot

The repository intentionally does not include screenshots containing local paths, private files, or unreviewed user data. Add a redacted public screenshot to this section only after manual review. The live product branding is **Plant Disease Aid** with the subtitle **Plant health screening**.

## Technology stack

- Python
- TensorFlow / Keras
- MobileNetV2 with ImageNet initialization
- Streamlit
- NumPy and Pillow
- Matplotlib for Grad-CAM rendering
- `unittest`/`pytest`-compatible test modules

## Workflow

1. Start the local Streamlit app.
2. Upload one clear JPG, PNG, or WEBP leaf image.
3. Review the image metadata and explicitly start screening.
4. Read the predicted class, confidence score, and class index.
5. Inspect the original image beside the Grad-CAM attention overlay.
6. Compare visible symptoms with trusted local agricultural or extension resources and consult a qualified expert before acting.

## Model details

The project uses a MobileNetV2 classifier with a 224×224 input and MobileNetV2 preprocessing applied once outside the saved model. The selected transfer-learning run used ImageNet initialization with the pretrained base frozen during the recorded training stage. Grad-CAM discovers the nested MobileNetV2 base and uses its final convolutional layer, recorded as `Conv_1` for the verified model.

The trained checkpoint, label mapping, artifact hashes, dataset, manifests, and evaluation outputs are intentionally excluded from this public source-only copy. The model and ImageNet-related redistribution terms must be reviewed before any checkpoint is published.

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

## Installation and local run

Create a Python environment, then install the pinned application requirements:

```bash
python -m pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

This public copy starts the interface but does not include a trained checkpoint or the stable mapping. The app therefore reports that the model cannot be loaded until permitted local assets are supplied. It must not be treated as a fully functional inference release until those assets are obtained lawfully and configured explicitly.

For a permitted local model bundle outside this repository, configure paths without editing source files:

```bash
export PLANT_DISEASE_CHECKPOINT=/absolute/path/to/best_model.keras
export PLANT_DISEASE_LABEL_MAPPING=/absolute/path/to/label_mapping.csv
export PLANT_DISEASE_ARTIFACT_HASHES=/absolute/path/to/artifact_hashes.json
streamlit run app/streamlit_app.py
```

The application supports `PLANT_DISEASE_PROJECT_ROOT` and `PLANT_DISEASE_MAX_UPLOAD_MB` as documented environment overrides. Do not commit secrets or private asset paths.

## Testing

Run the public-copy checks with:

```bash
python -m pip check
python -m compileall app
python -m pytest -q
```

The public source-only copy can verify imports, compilation, presentation, responsive CSS guards, branding, and safety text. Full checkpoint prediction and Grad-CAM regression require the excluded, lawfully obtained model bundle, mapping, artifact hashes, and compatible test fixtures. No model result is claimed without those resources.

## Dataset, licensing, and privacy

The training work used a PlantVillage-derived dataset and ImageNet initialization. The dataset, archive, private images, manifests, checkpoints, and generated evaluation outputs are not distributed here. Dataset, pretrained-weight, dependency, and source-code licenses must be verified independently before redistribution. This repository does not grant rights to the excluded assets.

The app is designed for local processing. Uploaded images are decoded in memory and are not intentionally persisted by the application. Do not upload personal, confidential, or otherwise restricted images to an environment you do not control.

## Known limitations

- The classifier is closed-set and always chooses one supported class, even for an unrelated plant or unfamiliar condition.
- Confidence is an uncalibrated model score, not proof of correctness or an out-of-scope detector.
- Grad-CAM is coarse, model-specific, and not proof of causal reasoning.
- Controlled PlantVillage-derived performance does not establish performance on real farm photographs.
- Near-duplicate or related plant captures may still cross dataset splits.
- The public source-only copy cannot perform model inference until permitted assets are supplied.

## Responsible use

Treat every output as an educational screening signal. Inspect more than one image when possible, compare symptoms with trusted local resources, and consult a qualified agricultural expert or local authority before treatment decisions. The app does not confirm a diagnosis.

## Future improvements

- Add a reviewed public screenshot and a repository license after rights approval.
- Add calibrated confidence and out-of-scope detection.
- Evaluate on diverse, real-world field photographs.
- Improve plant-instance separation and duplicate-aware validation.
- Provide an explicit, documented model-download workflow after checkpoint redistribution is approved.
