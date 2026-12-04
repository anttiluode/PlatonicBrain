# PlatonicBrain

**Can human EEG join the geometry of independently trained language, vision and hearing models?**

4 December 2026. A continuation of [PlatonicSense](https://github.com/anttiluode/PlatonicSense) and [PlatonicDreamProjector](https://github.com/anttiluode/PlatonicDreamProjector), inspired by [Sabi Brain-LLM](https://mind.sabi.com/about).

Sabi's published system trains query registers and an LLM adapter. Here we first keep both the public Neuralace EEG encoder and Qwen frozen, and ask whether a simple map generalizes to concepts and people absent from its fit. This is a research prototype, not a mind-reading product.

## Run on Windows / RTX 3060

Use your existing CUDA-enabled PyTorch environment (Python 3.13 if your installed wheels support it).
    
    git clone https://github.com/anttiluode/PlatonicBrain
    cd PlatonicBrain
    python3.13 -m pip install -r requirements.txt
    python3.13 run.py smoke
    python3.13 run.py download
    python3.13 run.py extract --trust-remote-code
    python3.13 run.py lens
    python3.13 run.py analyze
    python3.13 run.py steer
    python3.13 run.py state

Or after inspecting the custom code of the [EEG model](https://huggingface.co/Neuralace-AI/eeg-encoder-41ch-120hz/tree/main):

    python3.13 run.py all --trust-remote-code

The trust flag permits execution of external Hugging Face model code; inspect it first. The public model is CC BY-NC 4.0, not the same checkpoint as the 60k-hour announcement. Do not redistribute its weights with this MIT code. The run records model revisions where available. Downloads are resumable. Default subjects 01,02,03; approximately 2–3 GB of EEG plus model downloads, not the entire dataset. Set HF_HUB_DOWNLOAD_TIMEOUT=120 in cmd.exe if needed. No EEG hardware required.

Optional: use the same vocabulary and previously measured J-spaces of your three senses:

    python3.13 run.py all --trust-remote-code --senses ../PlatonicSense/runs/senses.npz

For more people (rerun extract/lens/analyze/steer after downloading):

    python3.13 run.py all --trust-remote-code --subjects 01,02,03,04,05,06 --concepts 128

Data: [THINGS-EEG1](https://openneuro.org/datasets/ds003825), Grootswagers et al. 2022, doi:10.1038/s41597-021-01102-7. The downloader retrieves BrainVision recordings and event TSV from OpenNeuro's public S3 mirror. Alternatively place files in data/ds003825/sub-XX/eeg/. No images are downloaded. The original TSV onset values appear in sample/ms units (1 kHz); the code checks the 100 ms RSVP spacing and recording bounds, and refuses ambiguous units. Override only after inspecting the actual event timing. Events are matched by exact object name, with digit-suffixed ambiguous names excluded.

## Stages and pre-run predictions

A. Extract frozen EEG hidden states at layers 4,8,12,16 from 2 s windows. Pool frames 100–500 ms after each event; compare raw EEG time-binned features and a negative-time window from a separate model call. THINGS is 10 Hz RSVP; adjacent images contaminate these windows, and the bidirectional encoder may see later events. These are exploratory event-locked features, not isolated thought recordings. The encoder was trained on longer crops. Its pretraining overlap with THINGS is unknown.

B. Compare centered concept Gram matrices with Qwen J-space and optional PlatonicSense spaces. Use one fixed split: fit on training concepts and all but the last subject; evaluate only held-out concepts in the last subject. Compare held-out retrieval via reduced-rank Procrustes and ridge against shuffled training correspondence. Report both concept averages and individual trials for the unseen person. Concept averages assume access to grouping labels for evaluation; they are not single-trial decoding. Map-free correlations have separate shuffled evaluation labels. A positive correlation alone could reflect visual features, taxonomy or stimulus ordering. Pre-stimulus is NOT a clean null in RSVP.

C. Compute Qwen J-directions as actual gradients of next-token logits at a neutral prompt and chosen block, not input embeddings. Fit EEG feature -> Qwen J direction on training concepts/subjects. Inject the predicted direction at the last prompt position in frozen Qwen, compare target logit increase against true direction (oracle), shuffled correspondence, and no patch. No concept names supplied as text during steering. Candidate vocabulary is restricted to single tokens; report rank within that vocabulary, not unrestricted free speech. This is a causal intervention on Qwen, not a measurement of causality in a brain.

D. Native state transplant: fit EEG features to Qwen's own hidden activation at the concept slot in a text template. Replace the placeholder activation in an otherwise identical prompt (no target name), comparing mapped states, shuffled bridges, and true native activation oracle. Report candidate rank plus unrestricted top token. This is separate from the J-direction push. A supervised EEG concept-readout J-space, Sabi-style register/LoRA bridge and EEG-to-SDXL generation remain follow-up experiments.

Predictions written before running: frozen EEG may beat shuffled alignment; raw signals may be competitive; held-out people are likely difficult; geometry may be stronger for broad kinds than exact words; native Qwen directions should provide a stronger steering ceiling. Negative outcomes count. No claim of a result before real data runs.

Outputs: runs/eeg.npz, runs/lens.npz, runs/analysis.json, runs/steer.json, runs/state.json. Synthetic smoke test is an algebra check only, never an EEG result. See --help for options. Use a fresh --out directory when changing conditions; extraction is resumable at subject granularity and checks cache settings. No raw EEG or model weights should be committed.
