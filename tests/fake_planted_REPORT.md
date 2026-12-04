# PlatonicBrain stage 2 — registers, sub-01 (`vD`)

Classification is the fuel gauge; causal J-space transfer is the experiment. The first experiment (run.py, runs/) is unchanged.

## 1. Fuel gauge A — decoding held-out images (every repetition of a held-out image is on the test side)

| readout | register | classes | chance | majority | top-1 | top-1 (reps averaged) | balanced | p vs majority |
|---|---|---|---|---|---|---|---|---|
| registers | identity | 40 | 0.025 | 0.025 | 0.716 | 0.800 | 0.716 | 6.3e-287 |
| registers | category | 5 | 0.200 | 0.200 | 0.628 | 0.713 | 0.628 | 2.6e-62 |
| registers | kingdom | 3 | 0.333 | 0.350 | 0.644 | 0.762 | 0.644 | 1.2e-26 |
| registers_mix | identity | 40 | 0.025 | 0.025 | 0.725 | 0.850 | 0.725 | 6.3e-293 |
| registers_mix | category | 5 | 0.200 | 0.200 | 0.647 | 0.787 | 0.647 | 2.2e-67 |
| registers_mix | kingdom | 3 | 0.333 | 0.350 | 0.656 | 0.750 | 0.658 | 8.3e-29 |
| probe | identity | 40 | 0.025 | 0.025 | 0.134 | 0.263 | 0.134 | 6.3e-19 |
| probe | category | 5 | 0.200 | 0.200 | 0.300 | 0.338 | 0.300 | 1.4e-05 |
| probe | kingdom | 3 | 0.333 | 0.350 | 0.400 | 0.450 | 0.398 | 3.6e-02 |
| random_encoder_registers | identity | 40 | 0.025 | 0.025 | 0.700 | 0.812 | 0.700 | 4.7e-277 |
| random_encoder_registers | category | 5 | 0.200 | 0.200 | 0.622 | 0.738 | 0.622 | 1.2e-60 |
| random_encoder_registers | kingdom | 3 | 0.333 | 0.350 | 0.637 | 0.700 | 0.638 | 1.3e-25 |
| raw_eeg_linear | identity | 40 | 0.025 | 0.025 | 0.825 | 0.938 | 0.825 | 0.0e+00 |
| raw_eeg_linear | category | 5 | 0.200 | 0.200 | 0.637 | 0.650 | 0.637 | 8.1e-65 |
| raw_eeg_linear | kingdom | 3 | 0.333 | 0.350 | 0.678 | 0.787 | 0.677 | 8.2e-33 |
| unseen_test_concepts | category | 5 | 0.200 | 0.200 | 0.165 | 0.200 | 0.165 | 9.1e-01 |
| unseen_test_concepts | kingdom | 3 | 0.333 | 0.400 | 0.175 | 0.200 | 0.161 | 1.0e+00 |

## 2. Fuel gauge B — each register steered by its own J-vector (lens at encoder layer 2, heads read layer 4)

Paper analog: own-vector top-1 92-100%, side-effect rho ~0.70 vs ~0 shuffled.

| readout | register | own-vector top-1 | chance | rel. logit change | side-effect rho | shuffled |
|---|---|---|---|---|---|---|
| registers | identity | 1.00 | 0.025 | 5.15 | 0.98 | 0.05 |
| registers | category | 1.00 | 0.200 | 4.93 | 0.96 | 0.24 |
| registers | kingdom | 1.00 | 0.333 | 4.28 | nan | nan |
| registers_mix | identity | 0.97 | 0.025 | 5.27 | 0.97 | -0.02 |
| registers_mix | category | 1.00 | 0.200 | 5.42 | 0.84 | -0.08 |
| registers_mix | kingdom | 1.00 | 0.333 | 4.92 | nan | nan |
| probe | identity | 1.00 | 0.025 | 3.27 | 0.97 | 0.04 |
| probe | category | 1.00 | 0.200 | 2.60 | 0.92 | -0.04 |
| probe | kingdom | 1.00 | 0.333 | 2.36 | nan | nan |
| random_encoder_registers | identity | 0.97 | 0.025 | 5.62 | 0.99 | 0.08 |
| random_encoder_registers | category | 1.00 | 0.200 | 5.31 | 0.92 | -0.28 |
| random_encoder_registers | kingdom | 1.00 | 0.333 | 4.73 | nan | nan |

Identity fuel gauge: **PASS** (identity decodes above majority at p<0.01, steers itself to top-1 >= 50%, and its side effects beat the shuffled prediction by > 0.1).

## 3. Transfer — EEG `registers` identity J-space vs toy/en_model (32 fitting concepts, 8 held-out)

**LM depth 0.53 — map-free (debiased CKA, null95)**: J_registers 0.444 (0.052), J_registers_mix 0.410 (0.059), J_probe 0.297 (0.063), J_random_encoder_registers 0.491 (0.072), static_head_rows 0.607 (0.044)

*eeg to lm*

| map | top-1 (shift) | median rank | side-effect rho |
|---|---|---|---|
| receiver_own_vector | 0.75 | 1 | 1.00 |
| rotation | 0.25 | 2 | 0.40 |
| whitened_rotation | 0.12 | 4 | 0.53 |
| ridge | 0.12 | 3 | 0.52 |
| shuffled_rotation | 0.00 | 22 | -0.21 |
| random_direction | 0.00 | 27 | -0.12 |
| probe_rotation | 0.00 | 4 | 0.38 |
| random_encoder_registers_rotation | 0.25 | 2 | 0.41 |

*lm to eeg*

| map | top-1 (shift) | median rank | side-effect rho |
|---|---|---|---|
| receiver_own_vector | 1.00 | 1 | 1.00 |
| rotation | 0.12 | 2 | 0.42 |
| whitened_rotation | 0.38 | 3 | 0.48 |
| ridge | 0.25 | 3 | 0.47 |
| shuffled_rotation | 0.00 | 20 | -0.11 |
| random_direction | 0.00 | 14 | -0.09 |

**LM depth 0.87 — map-free (debiased CKA, null95)**: J_registers 0.458 (0.056), J_registers_mix 0.408 (0.064), J_probe 0.306 (0.070), J_random_encoder_registers 0.506 (0.074), static_head_rows 0.629 (0.045)

*eeg to lm*

| map | top-1 (shift) | median rank | side-effect rho |
|---|---|---|---|
| receiver_own_vector | 0.75 | 1 | 1.00 |
| rotation | 0.50 | 2 | 0.42 |
| whitened_rotation | 0.12 | 4 | 0.58 |
| ridge | 0.12 | 3 | 0.58 |
| shuffled_rotation | 0.00 | 24 | -0.22 |
| random_direction | 0.00 | 27 | -0.16 |
| probe_rotation | 0.00 | 4 | 0.43 |
| random_encoder_registers_rotation | 0.25 | 2 | 0.41 |

*lm to eeg*

| map | top-1 (shift) | median rank | side-effect rho |
|---|---|---|---|
| receiver_own_vector | 1.00 | 1 | 1.00 |
| rotation | 0.38 | 2 | 0.40 |
| whitened_rotation | 0.38 | 3 | 0.47 |
| ridge | 0.25 | 4 | 0.47 |
| shuffled_rotation | 0.00 | 20 | -0.13 |
| random_direction | 0.00 | 14 | -0.09 |
