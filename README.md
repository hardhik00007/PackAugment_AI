# PackAugment AI V3 — Light product interface

This release replaces the V2 frontend with an ivory/olive/lime product landing page and eight separate, responsive hash-routed views. All V2 Python backend files, trained checkpoint files, Kaggle exports and samples are unchanged.

## Upgrade a working Mac installation
Stop the running server (Ctrl+C). Download `PackAugment_AI_V3.zip`, then:
```bash
cd ~/Downloads
unzip -o PackAugment_AI_V3.zip
cd PackAugment_AI
bash upgrade.sh && bash run.sh
```
Open http://127.0.0.1:8000 and hard refresh (Cmd+Shift+R). The ZIP contains no `.env` or `.venv`; your existing files are preserved. `upgrade.sh` checks dependencies and runs a model smoke test. For fresh installs use `bash setup.sh` instead; see the V2 setup notes below.

## UI verification
Offline Chromium rendering was tested with mocked API metadata: all eight views, desktop/tablet/mobile layout, file selection and persistence across views. Live server navigation is restricted in the build environment; the real backend and LLM calls must be verified on the target Mac. The landing-page viewfinder and lighting thumbnails are illustrative UI visuals, not actual detector outputs. Existing live inference and experimental evidence are unchanged.

## Original V2 documentation

# PackAugment AI V2 — Final Showcase Edition

Live package damage inspection and training-data augmentation, using the exact existing Kaggle baseline and augmented YOLO11n checkpoints. The original Kaggle metrics, plots, saved notebook previews and both checkpoints are bundled. No training, CUDA, Node or separate Kaggle import is required. Only run trusted model checkpoints from your own work. The full original dataset is not bundled; it is not needed for inference.

## Upgrade your existing Mac installation

Stop the old server with Control+C. Save PackAugment_AI_V2.zip to Downloads. This archive has the same top-level folder `PackAugment_AI`. It does not include `.env` or `.venv`, so extracting over your existing folder preserves them. Back up your old app first if desired (backup includes your local secrets, keep it private).

```bash
cd ~/Downloads
unzip -o PackAugment_AI_V2.zip
cd PackAugment_AI
bash upgrade.sh && bash run.sh
```

Open http://127.0.0.1:8000 and hard refresh (Cmd+Shift+R). Existing API configuration is preserved; V2 tries the configured Gemini model, its backup, and optional OpenAI, then returns a labeled local summary if none succeeds. Cloud availability is not guaranteed. If the old `.env` contains a retired model, configure the available Flash-Lite model (or use your own tested model).

Fresh installation (Python 3.11/3.12 required):

```bash
cd ~/Downloads
unzip -o PackAugment_AI_V2.zip
cd PackAugment_AI
# If necessary: brew install python@3.11
export PYTHON="$(brew --prefix python@3.11)/bin/python3.11"
bash setup.sh && bash run.sh
```

If Python 3.11 is already your default, omit the export. If dependencies are missing during upgrade, run `bash setup.sh` with the appropriate Python version. `setup.sh` creates a virtual environment and installs dependencies, then uses both bundled weights for a real prediction smoke test. No model training occurs.

## Optional Gemini / OpenAI integration

Stop the server and run the following in your default macOS Zsh terminal. Use a fresh key (rotate any key previously shared), paste it only into the hidden prompt. The application works without a key.

```bash
cd ~/Downloads/PackAugment_AI
read -rs 'API_KEY?Enter your new Gemini API key: '
echo
sed -i '' '/^GEMINI_API_KEY=/d; /^GEMINI_MODEL=/d; /^GEMINI_FALLBACK_MODEL=/d' .env
printf '\nGEMINI_API_KEY=%s\nGEMINI_MODEL=gemini-3.1-flash-lite\nGEMINI_FALLBACK_MODEL=gemini-2.5-flash-lite\n' "$API_KEY" >> .env
unset API_KEY
chmod 600 .env
bash run.sh
```

If desired, set `OPENAI_API_KEY` and `OPENAI_MODEL` using `nano .env`; this provider is tried after Gemini. Model access and quota depend on your account. HTTP 503 is retried with backoff, and HTTP 404/permission errors try another configured model. A fallback is explicitly rule-based, not an LLM response. By default only detector summaries are sent. Checking the consent box on an individual report sends a resized image to the configured cloud providers; use non-sensitive images only. The app does not persist uploads for ordinary detection. Batch artifacts are held temporarily; they expire from the session after 30 minutes and may be evicted earlier. Do not upload private warehouse or customer images on a public deployment.

## Demonstration flow

1. Live inspection: choose a built-in demonstration sample or upload a new package photo. Default confidence is 40%. Compare both detectors, download overlays and JSON. Model disagreement and no detection are explicitly marked. Prediction timing excludes checkpoint loading but includes prediction warmup, preprocessing and postprocessing.
2. Augmentation lab: generate localized texture warps, creases, tears or water stains plus lighting and appearance proxies. Compare original and variant. These are simulated 2D effects, not physically accurate material changes or live Stable Diffusion. The original notebook gallery documents SAM + Stable Diffusion outputs on Kaggle.
3. Batch studio: upload 1–12 training images (or use current image), optional matching `.txt` YOLO labels, choose 1–10 variants per image, max 60 total. If labels are missing, the baseline proposes boxes; damage variants are generated only on undamaged target boxes. Review each output and approve only plausible variants with accurate boxes/classes. Draft ZIP contains all unverified variants; reviewed ZIP contains explicitly approved nonempty-label variants. Reject errors and correct labels externally before training. Both contain images, annotations, manifest, YAML training fragment, and limitations. Do not treat pseudo-labels as ground truth or use held-out test data for training. Batch upload is intentionally capped for local CPU use.
4. Robustness laboratory: run the clean image + dim/bright/warm/cool/shadow/glare through both models. The table shows status, highest-confidence changes and consistency relative to clean. This is not accuracy or evidence of generalization without ground truth. Download JSON.
5. Research: actual original CSVs, plots and gallery. Real-only mAP50–95 82.75%, augmented 80.28%; low-data outcomes mixed. Multi-seed, packaging/severity subgroup and external evaluation remain pending. No results are invented.
6. AI assistant: local summary, optional consented cloud report, automatic retry/fallback, downloadable report.

## Deploy after local testing

This is a Python/FastAPI backend, not a static-only site. Dockerfile included. Install Docker Desktop on Mac if you want to verify the container:

```bash
cd ~/Downloads/PackAugment_AI
docker build -t packaugment-ai:v2 .
docker run --rm -p 8000:8000 packaugment-ai:v2
```

Docker disables external LLM calls by default. On a compatible Docker host, deploy the repository using the Dockerfile and expose the platform's `PORT` (default 8000). Use a private/authenticated service or restricted demo access, set resource limits (suggest at least 2–4 GB RAM and sufficient CPU), and allow longer requests for batch generation. Use host secret settings for credentials, never commit `.env`, and enable `ENABLE_LLM=true` only with access controls and quota safeguards. `.dockerignore` excludes `.env`, virtual environments and caches. A public deployment has not been created; host account, billing/access, and end-to-end testing are needed. Public deployment should also add authentication, upload/request rate limiting and stronger isolation. Batch state is process-local: use one worker, and download before expiration/restart. A separate static host cannot run the YOLO backend.

## Testing

`bash upgrade.sh` or `bash setup.sh` runs the real checkpoint smoke test on your Mac. Automated route/augmentation/review/retry tests use mocked detector/API outputs where indicated and do not represent measured model accuracy. During V2 build, 12 automated tests passed (including mocked inference and cloud requests), and Python/JavaScript/shell syntax checks passed. Browser navigation was blocked by the build environment; actual YOLO inference and live cloud generation must be verified on your Mac. The exact original notebook and imported research results are bundled as evidence; optional original dataset sample import: `python import_assets.py <results ZIP> --dataset <Nani ZIP> --notebook <notebook>`.

Dataset attribution: Nani Package Detection v2 (CC BY 4.0), https://universe.roboflow.com/nani-tmzf6/package-detection-5ozpr/dataset/2. Demo crops provenance in `samples/PROVENANCE.txt`.
