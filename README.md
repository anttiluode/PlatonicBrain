# PlatonicBrain

**Can human EEG join the geometry of independently trained language, vision and hearing models?**

4 December 2026. A continuation of [PlatonicSense](https://github.com/anttiluode/PlatonicSense) and [PlatonicDreamProjector](https://github.com/anttiluode/PlatonicDreamProjector), inspired by [Sabi Brain-LLM](https://mind.sabi.com/about).

Sabi's published system trains query registers and an LLM adapter. Here we first keep both the public Neuralace EEG encoder and Qwen frozen, and ask whether a simple map generalizes to concepts and people absent from its fit. This is a research prototype, not a mind-reading product.

## Stage 3 — Universal Brain Model (11 December 2026)

Meta's [Universal Brain Model](https://github.com/facebookresearch/universal-brain)
is a public pretrained encoder for five brain-recording modalities. This stage uses
its released EEG encoder, **not** the separate [brain perception decoder](https://github.com/facebookresearch/brain-perception-decoder).
The two frozen models now meet at the existing Qwen Jacobian lens rather than
through a trained language decoder. Qwen's layer 15 is the same block-output
depth used as the frame source in the LilBuddy family of experiments.

### First real result — 11 December 2026: a clean negative at this scale

[Analysis](runs/ubm/analysis.json) · [Steering](runs/ubm/steer.json) · [Run metadata](runs/ubm/eeg_meta.json)

The complete extraction, Qwen lens, alignment and intervention ran on an RTX 3060
under Python 3.13, UBM 0.1.1 and PyTorch 2.10.0+cu128. SDPA replaced packed Flash
Attention in all 12 applicable layers; both subjects retained all 63 channels.
The tiny checkpoint was pinned to `ff11aae548ba58e318f041e2aed581ee69f85383`.
There were 40 concepts × 4 trials × 2 participants (320 events), each measured
at both window lengths with matched pre-event controls. Alignment used 30
concepts from subject 01; the 10 held-out concepts from subject 02 were the
only test candidates (10% top-1 chance, 50% top-5 chance).
Qwen's layer 15 supplied the J-directions.

| Arm | Centered Gram r | Gram permutation p | Ridge top-1 | Shuffled top-1 | Single-trial top-1 | Ridge top-5 |
|---|---:|---:|---:|---:|---:|---:|
| UBM 1 s | +0.016 | .44 | 10% | 10.1% | 12.5% | 50% |
| UBM 8 s | −0.146 | .84 | 10% | 9.9% | 10% | 50% |
| Raw post-event | −0.032 | .62 | 10% | 10.4% | 2.5% | 20% |
| Pre-event UBM 1 s | −0.028 | .47 | 10% | 10.4% | 7.5% | 40% |
| Pre-event UBM 8 s | −0.170 | .93 | 0% | 10.3% | 15% | 50% |
| Pre-event raw | +0.250 | .04 | 10% | 9.9% | 10% | 60% |

Raw features are identical across the two window lengths by construction; the
table uses their 1 s arm's permutation results. The duplicate 8 s raw control's
independent null draws produced p=.55 post-event and p=.11 pre-event.
The nominal p=.04 on pre-event raw is not robust across the independent Monte
Carlo draws and multiple arms; importantly it is not evidence for the target
stimulus. Ridge top-1 permutation p-values are .83 and .84 for the two post-event
UBM arms; reduced-rank Procrustes gave 0/10 correct for both.
The 1 s single-trial result is 5/40, only one above the four expected at chance;
no single-trial significance claim is made.

**Causal steering at Qwen layer 15** (UBM 1 s, gain 0.15, 10 candidates):

| Direction | Top-1 by logit change | Mean target-relative logit gain |
|---|---:|---:|
| EEG-mapped | 10% | −0.015 nats |
| Shuffled map (5 repeats, mean) | 6% | +0.033 nats |
| Native Qwen J-direction oracle | 100% | +3.783 nats |

The EEG direction moved Qwen's logits but did not move the correct concept
preferentially. The oracle proves the intervention can work with an appropriate
direction; it does not establish that the EEG input contains such a direction.
The 1 s encoder improves raw median rank from 8 to 5, but remains close to
chance (shuffled median rank 5.46), with no top-1 gain.

**Conclusion.** Full-token mean pooling of this frozen EEG encoder, followed
by a simple cross-person, cross-concept linear bridge, failed to recover
specific concepts in Qwen J-space on this small RSVP test. Longer pooling did
not help; the negative Gram does not establish an inverse geometry. This is
consistent with losing event specificity through temporal averaging, not a
demonstration that the encoder preserves a genre or broad frame. The dataset
presents images roughly every 100 ms, and the 0.5 s UBM temporal patch is already
much longer than a stimulus. The 8 s window contains many unrelated images.
Only 30 training anchors, four trials per concept, one training subject and
one held-out subject limit the test. This is not a verdict on UBM's published
decoding capabilities or on the Platonic representation hypothesis.

A stronger next test would first measure EEG-side concept/category decoding
with event-locked features and a larger repeated-stimulus dataset, then compare
local temporal-patch pooling with global pooling. Only after a reliable
EEG-side readout should we test its J-space alignment and causal transfer.
Validate on more subjects, and keep pre-event and shuffled controls.

### Run with the EEG already downloaded for Stage 1

**Windows: use a separate virtual environment.** UBM 0.1.1 uses NeuralTrain
0.5.0, which requires PyTorch >=2.10. Installing it globally can replace the
CUDA PyTorch used by other projects. We confirmed the complete pipeline on
Windows/Python 3.13 using the dedicated environment below. The tested Windows PyTorch build
omits the packed Flash Attention kernel used by NeuralTrain's default path;
the adapter selects Meta's own per-sequence SDPA fallback (also available
explicitly via `--attention sdpa`), retaining CUDA. Leave the existing global
PyTorch 2.7.1+cu118 installation used by LilBuddy and other projects alone.

For a fresh environment (requires a suitable NVIDIA driver for CUDA 12.8):

```powershell
git pull
python3.13 -m venv .venv-ubm
.\.venv-ubm\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
@("torch==2.10.0+cu128","torchvision==0.25.0+cu128","torchaudio==2.10.0+cu128") | Set-Content ubm-constraints.txt
.\.venv-ubm\Scripts\python.exe -m pip install universal-brain==0.1.1 -c ubm-constraints.txt
```

If already installed, do not reinstall. Check the environment before proceeding:

```powershell
.\.venv-ubm\Scripts\python.exe -c "import torch; from torch.nn.attention.varlen import varlen_attn; from universal_brain import load_encoder, load_processor; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Expected: `2.10.0+cu128 12.8 True`. The variable-length attention API import is required by
NeuralTrain even though the adapter uses SDPA for Windows inference.
Use the same environment for all steps:

```powershell
.\.venv-ubm\Scripts\python.exe ubm.py smoke
.\.venv-ubm\Scripts\python.exe ubm.py extract --subjects 01,02 --size tiny --batch 4 --concepts 40 --trials 4
.\.venv-ubm\Scripts\python.exe run.py lens --out runs/ubm --lm-layer 15
.\.venv-ubm\Scripts\python.exe run.py analyze --out runs/ubm --lm-layer 15
.\.venv-ubm\Scripts\python.exe run.py steer --out runs/ubm --lm-layer 15 --arm ubm_1s --batch 4
```

The commands reproduce the first real run (40 concepts, four trials). To run a
larger experiment, adjust those counts and use a new `--out` throughout.
For only one duration, pass `--windows 1` or `--windows 8` (use a different
`--out` for alternative runs). Lower `--batch 1` if VRAM is tight.
If data are missing, download with
`.\.venv-ubm\Scripts\python.exe run.py download --subjects 01,02`.
Use `--senses ../PlatonicSense/runs/senses.npz` on both extraction and analysis
if that archive exists. This intersects vocabulary and compares brain geometry
with the language, visual and auditory concept geometries already measured there.

### What is being tested

* Match exactly the same event trials across the short (1 s, supported by the
  official UBM EEG tutorial) and standard 8 s windows, ending at +0.75 s after
  each event. Use equal-duration controls ending at -0.25 s. Raw time-bin
  features from the processor provide an additional reference arm.
* Pool every UBM token into a single vector. Does the longer, blurrier field
  carry specific concepts or only broad similarities? Test each duration separately
  against held-out concept names **and** a held-out participant, not a random trial split.
* Compare unaligned centered concept Gram matrices, reduced-rank rotation and
  ridge maps; report shuffled mappings and single-trial retrieval. Chance top-1
  is 1 / candidate count. Use `analysis.json` to choose a promising arm.
* Inject the mapped EEG direction into frozen Qwen and measure target-word
  logit changes against shuffled directions and a text-side oracle.
  This is an intervention at a fixed depth, not yet LilBuddy's later-channel
  rotation or an online BCI. No generated EEG labels are written into the prompt.

Outputs: `runs/ubm/eeg.npz`, `eeg_meta.json` (checkpoint revision, actual
channel names, events and timing), `lens.npz`, `analysis.json`, `steer.json`.
The original stages and their negative results stay intact.

Upload only the small result summaries, not the environment, weights or EEG arrays:

```powershell
git add -f runs/ubm/eeg_meta.json runs/ubm/analysis.json runs/ubm/steer.json
git status
git commit -m "Stage 3: Universal Brain Model EEG alignment results"
git push
```

**Limits.** The original RSVP paradigm shows a new image every ~100 ms; even 1 s windows contain
responses to several stimuli and 8 s windows to many more. Pre-event controls
are not blank rest and continuous filtering may mix time. Similarity could
come from visual/stimulus supervision rather than independent emergence of a
universal representation: UBM pretraining explicitly predicts pretrained
stimulus features (language, vision and audio), and dataset overlap has not
been ruled out. A result here is an alignment probe, not proof of mind reading,
ephaptic coupling or consciousness. A null result on this dataset need not
mean UBM cannot decode longer, isolated stimulus presentations. Stage 2's
THINGS-EEG2 experiment is a better next dataset for that question.

---

## Stage 1 — Run on Windows / RTX 3060 (original Neuralace encoder)

Stage 1 is separate from Stage 3 above. Use your existing CUDA-enabled PyTorch environment (Python 3.13 if your installed wheels support it).
    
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

---

# Stage 2: register heads on the encoder, then J-space (`brain_registers.py`)

4 December 2026, evening. Run 1 above stays exactly as it was: a clean negative. Stage 2 answers its two likeliest causes.
- **The EEG side had no semantic readout.** The paper's rule is that J-space needs one. Self-supervised V-JEPA 2 gained a J-space through a small trained attention classifier; DINOv2 with a linear probe did not.
- **There was far too little data per concept.** Run 1 had 8 trials of 10 Hz RSVP per concept, and the map was fitted on 60 anchors.

The design follows Sabi's Brain-LLM, reviewed by Sol and Astra:
- Learned **query registers** read the frozen encoder.
- Each register is one attention query with its own target: **identity** (concept), **category** and **kingdom**.
- Category and kingdom come from WordNet, so no language model touches the labels.

Classification is only the fuel gauge. Causal J-space transfer is the experiment.

**Data.** THINGS-EEG2 (Gifford et al. 2022) continuous recordings: BIDS BDF on [NEMAR nm000232](https://nemar.org/dataexplorer/detail?dataset_id=nm000232), with events.tsv giving each onset's global image number and concept name. That is about 5 GB per subject: 63 channels at 1 kHz and 5 Hz RSVP. OSF only holds preprocessed 1 s epochs, which are too short for the encoder's 12 s chunks.
- Training set: 1,654 concepts × 10 images × 4 repetitions.
- Test set: 200 unseen concepts × 80 repetitions.

The encoder runs over overlapping 12 s chunks, its natural crop length. Each image's 0–800 ms frames are cut from the continuous output.

**Splits.**
- Images 9 and 10 of every training concept are held out, with all their repetitions on the test side.
- The J-lens and steering use the *test* recordings: unseen concepts, disjoint chunks.
- Transfer concepts are split stem-disjoint.

| stage | what it does |
|---|---|
| `fetch` | Downloads one subject's `task-train` / `task-test` BDF recordings + events.tsv + channels.tsv from NEMAR, plus `image_metadata.npy`. `--list` shows the files and sizes first. `--source osf` lists and peeks inside the OSF zips. |
| `encode` | Frozen encoder over each recording. Per trial it saves the read-layer frames for the **real** encoder and a **random-layer** control, plus raw-EEG features. It also saves the 120 Hz input for later reruns. |
| `train` | Trains **independent registers** (queries never see each other) and, with `--mix`, the **mixing arm** (self-attention among register tokens, the artificial "parietal" mixer). Baselines: **linear probe**, **raw-EEG linear**, **random-encoder registers**. Saves register activations before the heads. Bonus: category/kingdom on the 200 *unseen* test concepts, with 80 repetitions averaged. |
| `lens` | J-lens through each head into encoder layer `--lens-layer` (default 8; heads read layer 12). **Self-steering fuel gauge** per register: top-1, relative logit change, and side effects vs the first-order prediction and a shuffled control. The identity register must pass before transfer runs. |
| `transfer` | Identity-register J-space vs the language model's **validated context-averaged J-lens** from [FinnishEnglishPlatonicAlignment](https://github.com/anttiluode/FinnishEnglishPlatonicAlignment) (Pythia-410M, run `runs/default`). Map-free kernels (with probe, random-encoder and static-head-row controls), then held-out causal steering **both ways**: EEG→LM and LM→EEG. Each direction is compared against rotation / whitened / ridge / shuffled / random, and EEG→LM also against the probe and random-encoder rotations. |
| `report` | `runs_registers/<name>/sub-XX/REPORT.md` |

```
python brain_registers.py fetch  --subject 01 --list     (see what is there first)
python brain_registers.py fetch  --subject 01
python brain_registers.py encode --subject 01 --trust-remote-code
python brain_registers.py train  --subject 01 --mix
python brain_registers.py lens   --subject 01 --trust-remote-code
python brain_registers.py transfer --subject 01 --trust-remote-code --fepa ..\FinnishEnglishPlatonicAlignment
python brain_registers.py report --subject 01
```

**Verified offline, with a synthetic world.** `tests/fake_world.sh` builds fake RSVP EEG and runs every stage through a fake encoder with the real encoder's interface, against the toy language model of FinnishEnglishPlatonicAlignment.
- **Planted world** (each concept's EEG pattern is a random linear image of the toy LM's J-vector):
  - register J-space vs LM: CKA 0.44–0.46 (null 0.05);
  - held-out transfer, top-1 among 40: EEG→LM 25–50% and LM→EEG 12–38%, against 0% for shuffled rotations.
- **Unplanted world** (random patterns): identity decodes at 94% and the fuel gauge passes, yet CKA is ≈0 and transfer is 0%. **Training on labels does not manufacture alignment.**
- **Design catch from the planted control.** Heads with a 2-layer MLP decode just as well but flatten class geometry: planted CKA 0.04 vs 0.45 without the MLP. The default head is therefore attention pooling → linear (`--mlp` restores the MLP).

**Not verified.**
- The BDF reader is tested on a synthetic BIDS recording: it drops targets, keeps only EEG channels and flags events that disagree with `image_metadata.npy`. The NEMAR download and the real encoder have never been run here.
- `encode` prints sites found and median amplitude per recording; check those first.
- Expect several GB of raw data per subject.
