# Public model-unavailable mode

The public Streamlit release intentionally ships without the trained
checkpoint and its supporting runtime artifacts. Their redistribution
permissions remain unresolved. The application therefore treats model loading
as an optional capability and keeps the public interface usable when the
artifacts are absent.

## Behavior when artifacts are absent

The normal light botanical page is rendered in full, including:

- the leaf-based header and status indicator;
- the upload area;
- Guide and Supported Classes navigation;
- the safety and privacy notices; and
- a friendly **Model unavailable** status panel.

The status panel states:

> The public demo interface is available, but the trained screening model is
> not included in this repository. Run the application locally with approved
> model assets to enable prediction and Grad-CAM.

It also states that no prediction is being generated. The technical expander
lists only the relative artifact paths that are absent; private machine paths
are not shown in the main interface.

The class register shown in this state is a display-only, stable 15-class
register. When the model is available, the existing mapping loaded by
`app/inference.py` remains authoritative.

## Upload behavior without a model

An uploaded image may be previewed and its non-sensitive file metadata may be
shown. The unavailable branch returns before inference, confidence rendering,
or Grad-CAM generation. It does not show a Run screening action, disease
label, confidence score, or heatmap. The image is handled in memory by the
existing upload path and is not intentionally persisted by the public app.

## Running locally with approved artifacts

Keep approved artifacts outside this public repository and configure the
existing application with environment variables:

```bash
export PLANT_DISEASE_CHECKPOINT=/path/to/best_model.keras
export PLANT_DISEASE_LABEL_MAPPING=/path/to/label_mapping.csv
export PLANT_DISEASE_ARTIFACT_HASHES=/path/to/artifact_hashes.json
streamlit run app/streamlit_app.py
```

This UI change does not alter `app/inference.py`, preprocessing, the model
architecture, class ordering, Grad-CAM implementation, manifests, or source
images. The available-model path continues to use the existing predictor and
the existing screening flow.

## Public-safety boundary

No checkpoint, dataset, private image, manifest, credential, secret,
evaluation log, or personal information is included in this release. The
public application does not claim that a prediction is available unless the
approved local runtime artifacts actually load.
