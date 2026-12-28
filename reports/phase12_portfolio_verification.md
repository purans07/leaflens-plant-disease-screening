# Phase 12 Portfolio Verification

Date: 2026-12-28

## Scope

This phase completed the public portfolio presentation for the Streamlit source-only repository. The public UI, repository documentation, screenshot gallery, and responsive presentation layer were reviewed without adding the private model bundle or dataset.

## Hosted UI evidence

The hosted URL `https://leaflens-plant-disease-screening.streamlit.app` was opened and reviewed in a desktop browser and at a 390×844 responsive viewport. The observed public state:

- Light botanical interface with the Plant Disease Aid leaf mark.
- Model-unavailable status with the honest no-prediction message.
- Upload preview section, Guide section, Supported Classes section, privacy notice, and safety guidance present.
- Fifteen supported classes visible in the class register.
- No public prediction, confidence, or Grad-CAM result shown while model assets are absent.
- Desktop and responsive checks reported no horizontal overflow at the inspected widths.

The hosted review is UI evidence only. It is not evidence that a prediction is correct, that the model is publicly available, or that the app is certified for physical mobile devices.

## Changes in this phase

- Added the public screenshot gallery under `assets/screenshots/`.
- Repaired the small-screen header so its three header columns stack instead of squeezing the product mark and title into one row.
- Extended the presentation test with responsive stack/width guards.
- Reworked the public README with hosted access, screenshots, workflow, class register, model/Grad-CAM explanation, local setup, testing, privacy, licensing, limitations, and author information.

## Verification

- Public presentation unittest: passed before final documentation-only changes.
- Public `pip check`: passed.
- Public Python compilation: passed.
- Private inference/model outputs: not changed and not rerun in this public portfolio phase.
- Public artifact guard: no checkpoint, dataset, manifest, private image, evaluation log, credentials, or secret was added.

## Current public limitation

Model and ImageNet-related redistribution permissions remain unresolved. The repository therefore remains a safe source-only public UI release. The hosted app must not claim public prediction until approved artifacts are supplied through a lawful, documented mechanism.
