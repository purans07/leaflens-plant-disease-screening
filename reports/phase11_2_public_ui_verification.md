# Phase 11.2 public UI verification

Status: complete for the public model-unavailable UI; Phase 11.3 not started.

## Scope

This phase adds a graceful public Streamlit state for the intentional absence
of model artifacts. Only public-safe UI, CSS, presentation tests, and this
documentation were changed. The inference implementation and private model
artifacts were not changed or copied into the public release.

## Changes verified

- Model-load failure now renders the full light botanical interface instead of
  returning after a warning.
- The header reports **Model unavailable** and the interface still exposes the
  upload section, Guide, Supported Classes, safety notice, and local-run
  guidance.
- The status panel uses the required public explanation and explicitly says
  that no prediction is being generated.
- Technical details expose only relative missing artifact paths inside an
  expander.
- An uploaded image is previewed with safe metadata in unavailable mode. The
  flow returns before prediction, confidence, or Grad-CAM output.
- The model-available branch continues to call the existing predictor and
  Grad-CAM code without changing preprocessing or model behavior.

## Test evidence

### Public release checks

From the public release directory:

```text
python -m pip check                         passed
python -m compileall app src                passed
python -m unittest discover ...             6 passed
```

The live local public copy was also inspected in a browser with the model
artifacts unavailable. It rendered the complete page, Guide and Classes
navigation, and the upload preview. The viewport reported no horizontal
overflow. The unavailable state had no Run screening action and no rendered
prediction result. Text referring to confidence or Grad-CAM was explanatory
only and stated that neither was generated.

### Approved local-artifact regression

Using the existing private artifacts outside this public repository, the
existing public-copy inference module was exercised on the verified Potato
early-blight sample. It returned:

```text
display name: Potato — Early blight
class index:  2
confidence:   0.914249122143
Grad-CAM:     Conv_1
```

This was a read-only regression check; no artifact was copied into or added to
the public repository.

The original project test suite was run unchanged:

```text
python -m unittest discover -s app/tests -p 'test_*.py' -v
11 tests passed
```

The suite covered inference, preprocessing/output behavior, Grad-CAM, model
resource reuse, safety guidance, and the existing presentation checks.

## Limitations

The public repository cannot produce a prediction without approved runtime
artifacts. The local available-model regression does not grant permission to
redistribute those artifacts and is not evidence that the public deployment
has a model. Browser verification was performed against the local public copy;
the hosted deployment still depends on the pushed source rebuilding
successfully.

## Artifact and privacy audit

No `.keras` checkpoint, dataset image/tree, manifest, private image, model
metadata, evaluation log, credential, or secret was added. The committed
scope is limited to:

- `app/streamlit_app.py`
- `app/ui/styles.css`
- `app/tests/test_ui_presentation.py`
- `docs/public_model_unavailable_mode.md`
- `reports/phase11_2_public_ui_verification.md`

The original checkpoint, mapping, artifact-hash file, inference code, model
outputs, and datasets remain outside the public release.
