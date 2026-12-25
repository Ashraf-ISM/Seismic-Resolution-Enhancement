# Reproducibility & File-Integrity Report

**Study ID:** `MAP_ABLATION_STUDY_2026`  
**Overall Status:** **`PASS`**  
**Machine-Readable Records:** [`validation/input_manifest.json`](validation/input_manifest.json) · [`validation/reproducibility_check.json`](validation/reproducibility_check.json)

---

## 1. Execution Summary & Environment

| Field | Value |
|---|---|
| Start time | `2026-12-18T20:57:10` |
| End time | `2026-12-18T20:58:33` |
| Total wall-clock runtime | `83.1 s` (7 M-B runs + parity oracle + metrics + 7 F3 IL 362 runs) |
| Command | `MPLCONFIGDIR=/tmp/mpl .venv/bin/python MAP_ABLATION_STUDY_2026/run_ablation.py` |
| Dry-run log | `MAP_ABLATION_STUDY_2026/logs/dry_run.log` (`256 × 64` crop; passed prior to full run) |
| Full execution log | `MAP_ABLATION_STUDY_2026/logs/execution.log` |
| Random seed | `42` (`torch.manual_seed(42)` + `torch.use_deterministic_algorithms(True)`) |
| Python | `3.11.16` |
| Platform | `Linux-6.8.0-149-generic-x86_64-with-glibc2.35` |
| NumPy | `2.4.6` |
| SciPy | `1.17.1` |
| Pandas | `3.0.6` |
| PyTorch | `2.14.1+cpu` (`cuda_available = False`, `torch_num_threads = 4`) |
| Output isolation | `MAP_ABLATION_STUDY_2026/` only |

### Per-Experiment Wall-Clock Runtimes

| Exp | Marmousi2 `M-B` (`1061 × 681`) | F3 `IL 362` (`923 × 951`) |
|---|---:|---:|
| A1 Data-only | `4.227 s` | `5.408 s` |
| A2 Data + Prior | `4.066 s` | `5.398 s` |
| A3 + Cauchy | `4.057 s` | `5.362 s` |
| A4 + TVx | `4.115 s` | `5.443 s` |
| A5 Full MAP | `4.203 s` | `5.476 s` |
| B1 L1 sparsity | `3.950 s` | `5.158 s` |
| B2 L1 data | `4.214 s` | `5.505 s` |

---

## 2. Ten-Point Integrity & Reproducibility Checklist

| # | Requirement | Result | Evidence |
|---:|---|---|---|
| 1 | SHA-256 of input seismic, reference reflectivity, wavelet & checkpoint | **PASS** | Recorded in `validation/input_manifest.json` (Section 4 below). |
| 2 | Record all hyperparameters and loss weights | **PASS** | `configs/ablation_configs.json` + per-run `results/<slug>/config.json`. |
| 3 | Record software versions & execution environment | **PASS** | Section 1 & `validation/input_manifest.json`. |
| 4 | Record random seed | **PASS** | `seed = 42` in config, manifest, and every solver call. |
| 5 | Save exact experiment configuration per run | **PASS** | `results/{data_only,data_prior,data_prior_cauchy,data_prior_cauchy_tvx,full_map,l1_sparsity,l1_data}/config.json`. |
| 6 | Record start time, end time & runtime | **PASS** | `20:57:10` → `20:58:33` (`83.1 s`), plus per-run `elapsed_s`. |
| 7 | Verify frozen U-Net parameters unchanged in memory | **PASS** | `requires_grad = False` asserted for all tensors; pre/post parameter SHA-256 identical (`5dbf2062611fd1e2cf33f3d846e92eab4fb868ae493321062f96831d5b7f2616`). |
| 8 | Verify no existing checkpoint or protected file overwritten | **PASS** | `20/20` protected manifest files + `10/10` watched input/code files identical pre and post. |
| 9 | Verify outputs written strictly inside `MAP_ABLATION_STUDY_2026/` | **PASS** | `8/8` guarded repository directories maintained identical recursive file counts pre and post. |
| 10 | Verify numerical stability (no NaNs/Infs) & `A5` parity | **PASS** | `all_outputs_finite = true`; `A5` matches unmodified Stage 5 v2 to `0.000e+00`. |

---

## 3. Solver Parity & Determinism Audit

| Check | Result | Notes |
|---|---|---|
| `R_4c` (`α_4C × R_4c_raw`) vs. saved `MB_Piecewise_Q70_GainBal_R_4c` | `max \|diff\| = 0.000e+00` | Bit-for-bit identical prior (`α_4C = 3.9996275901794434`). |
| `A5_wrapper` vs. unmodified `run_physics_guided_scenario_v2` | **`max \|diff\| = 0.000e+00`** (`interior_max = 0.0`, `RMSE = 0.0`) | Bit-for-bit identical across all `1061 × 681 = 722,541` samples. |
| `A5` vs. saved `MB_Piecewise_Q70_GainBal_R_e0` | `max \|diff\| = 3.958e-05`, `RMSE = 1.265e-07` | Matches benchmark `table1_marmousi2_track_m1_metrics.csv` to all 4 reported decimals on every shared metric. |
| PyTorch `F.conv1d` vs. SciPy `forward_convolve_np` | `< 1e-3` (asserted per run) | Exact forward-operator consistency verified on all 14 runs (7 M-B + 7 F3). |
| `A4` vs. `A5` (`M-B`) | Top collar `0.7197`, bottom collar `0.7227`, `[46:-46]` `2.388e-02` (at `idx=46`), `[76:-76]` `6.626e-04` | Confirms `L_TVt` acts strictly in boundary collars with weak convolution coupling near `idx=46`. |
| `A1` vs. `A2` interior RMSE (`M-B`) | `0.696230` | Confirms strong separation when enabling `L_prior`. |

### Note on Multi-Threaded Float32 Determinism Fix

An initial full run (prior to enabling deterministic algorithms) failed a strict `max |diff| < 1e-6` assertion between `A5_wrapper` and `run_physics_guided_scenario_v2` with a single-pixel discrepancy of `4.496e-03`. An isolated diagnostic confirmed that `v2` vs. `v2` and `wrapper` vs. `v2` were both `0.000e+00` when run identically, and traced the `4.496e-03` excursion to non-deterministic multi-threaded oneDNN/OpenMP float32 reduction (`~1e-9` ULP jitter) amplified by Adam (`lr / eps = 0.04 / 1e-8 = 4 × 10⁶`, yielding `0.04 × 1e-9 / 1e-8 = 4 × 10⁻³`) at a near-zero-gradient pixel. Enabling `torch.use_deterministic_algorithms(True)` before both the oracle call and inside `run_map_ablation_solver` completely eliminated the jitter, yielding **`0.000e+00`** bit-for-bit parity on the full `1061 × 681` grid. The residual `3.958e-05` (`RMSE = 1.265e-07`) difference relative to the previously saved `R_e0` arises solely from that original benchmark run not having enabled PyTorch deterministic mode.

---

## 4. SHA-256 Hashes

### 4.1 In-Memory / Input Arrays (`validation/input_manifest.json`)

| Array | SHA-256 |
|---|---|
| Frozen 2D `UNetSmall` parameters (483,153 params, pre = post) | `5dbf2062611fd1e2cf33f3d846e92eab4fb868ae493321062f96831d5b7f2616` |
| `S_obs` (`M-B`, `1061 × 681`, `float32`) | `818f48150a2392ebe9687510d888ed8778a25aa581380eed47e599acd40c5da1` |
| `R_phys` (`M-B`, `1061 × 681`, `float32`) | `f31d6367d1c9ea0d65dcd1f5f1a6cf04ff8e8aa9833cba8c1928585d91d823ce` |
| `w_known_stationary_2ms` (`L = 61`, `float64`, saved in `validation/`) | `a03b9ead8bc28929aded78ff00ed1c2cea63ddcbac1694502b524478117d5d12` |
| `w_target_ormsby_2ms` (`6–12–78–96 Hz`, `L = 61`, `float64`) | `d08368726d30b3b986266ae874247b8749e2441a7938f0a320b34d371d5ec713` |
| `R4c_raw` (`1061 × 681`, `float32`) | `2e3dc5d15acacb5d6d7855fc49a32c2051ad35c6b9061f5ec451c65eb098e908` |
| `R_e0_saved_reference` (`1061 × 681`, `float32`) | `f4f80771073ba260c02d2b119cdc20e434d91c8f7c2c3541713058ec53302b8d` |

### 4.2 Ten Watched Input & Source Files (Verified Identical Pre & Post)

| File (relative to repository root) | SHA-256 |
|---|---|
| `notebooks/outputs/stage4c/unet_4c_best.pt` | `a69f2d108ffb29bbc84386dc386bdec283451370e9f820f2528e5bc382bae70a` |
| `notebooks/stage6_marmousi_benchmark/outputs/marmousi2_track_m1_primary_12db.npz` | `adffc7f8c3bd460b925a2eaa91c6cd5f5737231c8d1142e3373a159807b81328` |
| `data/marmousi2/processed/marmousi2_twt_2ms_dx25m.npz` | `8e0cf5118aedab96746a9c7275eb8cd4317c564ca7d34decbb8b81a8c6163122` |
| `notebooks/stage6_marmousi_benchmark/config/marmousi2_benchmark_config.yaml` | `6faa1a8db646110dd64360d76f923d835b31be58d1ea57f40ad54c55bcbf4f0e` |
| `notebooks/stage6_marmousi_resolution_study/outputs/scale_factors.json` | `fb260f6781a7f1a60454e1ba687187bdfd4f2000fc1e59e8db50c4cd37913aae` |
| `notebooks/stage5/corrected_validation/scripts/physics_guided_model_v2.py` | `aa60c5f3f02c6868239c23b8880db78fb4c7a0f71e7255073d8cd37c88ea8b27` |
| `notebooks/stage5/scripts/physics_guided_model.py` | `5816d618d15bfc92eba1f4843e8daea2c1275a69787ee08df9faa72cac58c70a` |
| `notebooks/stage5/config/stage5_config.yaml` | `2691a90266c3e88c2cbba83183257bdaa9d578f8c9ee8d385a4504d482b3cde1` |
| `notebooks/outputs/f3_reconstruction/il362_original_seismic.npz` | `608cb7c8c21f3e658947945ae630c7e30cf068115389b156b3ba78ac3e88cb88` |
| `notebooks/audit/wavelet_calibration/wavelets/well_lsq_joint_opendtect_wlt_600_1300ms_2ms.npy` | `69aa15598fa9bbccd44ff714b325ac154edac1fa8ca222ef734ab5d3298c214c` |

### 4.3 Twenty Protected Repository Manifest Files (`20/20` Matched Pre & Post)

Verified against `notebooks/stage6_synthetic_validation/manifests/protected_files_sha256_before.json`:

| # | Protected File | SHA-256 (verified) |
|---:|---|---|
| 1 | `notebooks/outputs/stage4c/unet_4c_best.pt` | `a69f2d108ffb29bbc84386dc386bdec283451370e9f820f2528e5bc382bae70a` |
| 2 | `notebooks/outputs/stage4b/unet_4b_best_signed.pt` | `dfe9ce2f8e3fe352732b805cfc71a3ae41f84486ab4558bf339b2d8d1b2b1910` |
| 3 | `notebooks/outputs/stage4/unet_synthetic_best.pt` | `c0830af6e82047b02dceec0c552a86f176bfc38fa205582977f1a310110f2d1a` |
| 4 | `notebooks/stage5/scripts/physics_guided_model.py` | `5816d618d15bfc92eba1f4843e8daea2c1275a69787ee08df9faa72cac58c70a` |
| 5 | `notebooks/stage5/stage5_run_manifest.json` | `55ca46ece4c329976c9d416192811fb67db8488da33cc5111ab4f8ed12761c5f` |
| 6 | `notebooks/stage5/outputs/baseline/il362_original_seismic_2ms_norm.npy` | `a9c25f8761ee5f9338b71f46d7466c50e283b5c32cc0c94d05883d56a580b459` |
| 7 | `notebooks/stage5/outputs/S1_well_lsq/il362_S1_enhanced_seismic.npy` | `0ab6bf7447c91488695b85e5e3e02b39fc1d353b58b9cd332692cf08dba657be` |
| 8 | `notebooks/stage5/outputs/S2_statistical/il362_S2_enhanced_seismic.npy` | `8d122e31ef081ab50d7ea7e95de36dfa73313036909d4e66f89705b182e1b44d` |
| 9 | `notebooks/stage5/validation/validation_manifest.json` | `4b81eb9f21c1f957c4e889f7f511fea51d0b978bb451d3b10a98643426528db0` |
| 10 | `notebooks/stage5/validation/Stage5_Validation_Report.md` | `54ebc45a8ede760156bfc943cfd28cd9fa9a3a3b3a66879fc24f37d16a63b20c` |
| 11 | `notebooks/stage5/corrected_validation/corrected_validation_manifest.json` | `189032ef02d32c898964f53b663ee418c87e83edf2c7c75d3e250ed17ac63f95` |
| 12 | `notebooks/stage5/corrected_validation/Stage5_Corrected_Validation_Report.md` | `9080b678745ad958de742a7a06e1a43c8c3ad0596f38ede5360bc7faf8bd95c9` |
| 13 | `notebooks/stage5/corrected_validation/scripts/physics_guided_model_v2.py` | `aa60c5f3f02c6868239c23b8880db78fb4c7a0f71e7255073d8cd37c88ea8b27` |
| 14 | `notebooks/stage-1-synthetic-data/seismic_synth.py` | `669094eee186660584937cc4152ccf51ee2a2a2b08e0499fa8fd802205925bda` |
| 15 | `notebooks/stage-1-synthetic-data/data/test_ood_sections.npz` | `df662b5eb49adc3eb184e759b672926b5b0d02cf079a683fecd624263b19810b` |
| 16 | `data/synthetic/corrected_dataset/reflectivity.npy` | `bfdedadab13cc5bfe6f4dc7fa93b9fb0cc1d7448cbf383cbf1a96d0012d53297` |
| 17 | `data/synthetic/corrected_dataset/seismic_noisy.npy` | `aab4b9e6ae0d76a1ada2d25540717ed420a416b91c0ed8bba6bee0affa5fae19` |
| 18 | `data/synthetic/corrected_dataset/seismic_clean.npy` | `8d7677718501748c9768e7ca606da4056c4c10d4597616faef3b0f081d7a1786` |
| 19 | `notebooks/stage6_final/tables/task3_unified_quantitative_benchmark.csv` | `4d8d6b2b68b9b5b00cd38b90e7a7aef025add60a0c4d249d4e55a54d069a1fe7` |
| 20 | `notebooks/stage6_final/reports/Stage6_Final_Validation_Report.md` | `9b21e717168e7b4af5dd7bd46f84c933b89bc04272b8bf8389f996a6cef874fc` |

### 4.4 Guarded Directory File Counts (`8/8` Unchanged Pre & Post)

| Guarded Directory | Recursive File Count (Pre = Post) |
|---|---:|
| `notebooks/stage5` | `267` |
| `notebooks/stage5_nonstationary` | `39` |
| `notebooks/stage6_final` | `57` |
| `notebooks/stage6_synthetic_validation` | `36` |
| `notebooks/stage6_marmousi_benchmark` | `24` |
| `notebooks/stage6_marmousi_resolution_study` | `68` |
| `notebooks/outputs` | `247` |
| `data` | `112` |

---

## 5. Exact Reproduction Commands

```bash
cd /home/ashraf/Desktop/seismic_resolution_enhance

# Verify integrity & run all 7 configs (M-B primary + F3 IL 362 secondary)
MPLCONFIGDIR=/tmp/mpl .venv/bin/python MAP_ABLATION_STUDY_2026/run_ablation.py

# Regenerate all 5 publication-quality 300-DPI PNG figures
MPLCONFIGDIR=/tmp/mpl .venv/bin/python MAP_ABLATION_STUDY_2026/generate_figures.py
```

*Note:* If `MAP_ABLATION_STUDY_2026/` already contains prior results you wish to keep separately, rename or copy the folder before rerunning; running `run_ablation.py` writes only inside `MAP_ABLATION_STUDY_2026/` and will immediately abort if any protected SHA-256 hash or guarded-directory count changes.
