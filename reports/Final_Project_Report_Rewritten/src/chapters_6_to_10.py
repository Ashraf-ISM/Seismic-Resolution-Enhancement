"""Chapters 6-10 and Appendix A in simple, natural academic English."""

CHAPTERS_6_TO_10 = [
    {
        "title": "Model Architecture and Training Strategy",
        "sections": [
            {
                "title": "Choice of the Compact UNetSmall Backbone",
                "blocks": [
                    (
                        "p",
                        "For the offline neural prior, we kept the exact UNetSmall encoder-decoder "
                        "architecture established earlier in the repository so that comparisons "
                        "across stages remain fair. The network takes a single-channel 128 x 128 "
                        "seismic patch (time by trace at 2 ms sampling) and outputs a single-channel "
                        "128 x 128 signed reflectivity patch. It contains 483,153 parameters in total "
                        "(Table [tref:tab_6_1]), small enough to train and run on CPU while keeping "
                        "skip connections at every resolution scale to preserve event timing.",
                    ),
                    ("table", "tab_6_1"),
                    (
                        "p",
                        "Two implementation choices are worth mentioning. First, GroupNorm(8) is "
                        "used after convolutions instead of BatchNorm because small batch sizes "
                        "(batch size 8) and wide amplitude variations between quiet and bright-spot "
                        "patches make batch statistics noisy. Second, the final 1 x 1 output layer "
                        "is strictly linear with no tanh, sigmoid, or ReLU activation, allowing the "
                        "network to predict unbounded positive and negative reflection coefficients "
                        "symmetrically.",
                    ),
                ],
            },
            {
                "title": "Failure Diagnosis in Earlier Models (Stage 4 and Stage 4B)",
                "blocks": [
                    (
                        "p",
                        "Before selecting Stage 4C, we audited two earlier checkpoints that still "
                        "sit inside the repository. The earliest Stage 4 model "
                        "(unet_synthetic_best.pt), trained for only 5 epochs on the legacy Stage 3 "
                        "dataset, suffered complete negative-reflector collapse. On its own test "
                        "set, negative recall was 0.0%; on F3 IL 362 it output zero samples below "
                        "-0.01, and roughly 49% of its mean FFT magnitude landed above 125 Hz as "
                        "sharp positive spikes. Running a polarity sign-flip test produced nearly "
                        "the same positive fraction (0.0531 vs 0.0529), showing it had failed to "
                        "learn antisymmetric reflection physics.",
                    ),
                    (
                        "p",
                        "Stage 4B resumed training on the section-disjoint sparse 6.4.1 dataset "
                        "(10-19 interfaces per trace) for 40 epochs. That run fully restored "
                        "polarity balance, reaching r = 0.822 with positive/negative recall of "
                        "0.918 and 0.966 on its own sparse test set. Yet when we evaluated Stage 4B "
                        "on denser, Q-attenuated F3-like synthetic data, correlation dropped sharply "
                        "to 0.233 and sign agreement fell to 0.593. This proved that clean sparse "
                        "training data alone cannot prepare a network for dense offshore basins.",
                    ),
                ],
            },
            {
                "title": "Stage 4C Pretraining, Checkpoint Selection, and Freezing",
                "blocks": [
                    (
                        "p",
                        "Stage 4C addressed the domain gap by training UNetSmall on the RGT+Q "
                        "synthetic dataset (400 training sections, 100 validation sections; "
                        "2,400 patches at 2 ms). Training used Adam with learning rate 5e-4, weight "
                        "decay 1e-5, L1 loss, gradient clipping at 1.0, batch size 8, and "
                        "ReduceLROnPlateau scheduling, with a maximum of 25 epochs and early "
                        "stopping patience of 5 epochs on validation correlation.",
                    ),
                    (
                        "p",
                        "We verified the saved checkpoint metadata (unet_4c_best.pt, SHA-256 "
                        "a69f2d108ffb29bb...) directly. The best model was selected at epoch 22 "
                        "with a validation correlation of 0.6688 (validation L1 = 0.2217). Earlier "
                        "drafts mixed up validation and test correlation here. The separate held-out "
                        "200-section F3-like synthetic test set (seeds 700,000-700,199) gives "
                        "r = 0.6272 (L1 = 0.2201, RMSE = 0.4279, R^2 = 0.3920), with positive and "
                        "negative recall within +/-1 sample of 0.7556 and 0.7369, sign agreement "
                        "of 89.99%, and antisymmetry corr(f(-x), -f(x)) = 0.9593 (0.951 on real "
                        "F3 IL 362).",
                    ),
                    (
                        "p",
                        "Once selected, the Stage 4C weights were locked read-only and verified by "
                        "SHA-256 before and after every later experiment. At field inference time, "
                        "tiled 128 x 128 windows slide across the input section with stride 64 (50% "
                        "overlap) and smooth Hann tapering (floor 0.05) to remove tile seams. "
                        "No F3 traces, wells, or Marmousi2 patches were ever shown to the network "
                        "during training or checkpoint selection.",
                    ),
                ],
            },
            {
                "title": "Why the Frozen Prior Is Combined with MAP Optimization",
                "blocks": [
                    (
                        "p",
                        "Even a polarity-balanced U-Net has two weaknesses when run alone on field "
                        "data. First, it has no explicit wavelet input, so it implicitly assumes "
                        "the phase and spectrum seen during synthetic training. Second, nothing "
                        "stops its predicted reflectivity from disagreeing with the observed seismic "
                        "trace after forward convolution. Wrapping the frozen U-Net inside the "
                        "Stage 5 v2 MAP solver fixes both issues: the solver enforces exact "
                        "consistency with whichever scenario wavelet W_k is supplied, keeps bright "
                        "amplitudes honest, and allows uncertainty propagation across wavelets "
                        "without touching the neural weights.",
                    ),
                ],
            },
        ],
    },
    {
        "title": "Experimental Results",
        "sections": [
            {
                "title": "Model Evolution Across Synthetic Pretraining Stages",
                "blocks": [
                    (
                        "p",
                        "Table [tref:tab_7_1] summarizes the progression from the initial collapsed "
                        "Stage 4 checkpoint through Stage 4B and into the selected frozen Stage 4C "
                        "prior. Although Stage 4B reports a higher in-domain correlation (0.822), "
                        "that number reflects simpler sparse sections with clean wavelets. On "
                        "realistic dense, attenuated synthetics, Stage 4C improves correlation "
                        "nearly threefold over Stage 4B (0.627 vs 0.233) while maintaining balanced "
                        "positive and negative recall.",
                    ),
                    ("table", "tab_7_1"),
                ],
            },
            {
                "title": "Synthetic Ground-Truth Validation (Tracks A, B, and C)",
                "blocks": [
                    (
                        "p",
                        "To measure accuracy where true reflectivity and clean target seismic are "
                        "both known, we evaluated the frozen U-Net and Stage 5 v2 across Track A "
                        "(50 independent in-domain RGT+Q models) and Track B (30 cross-domain "
                        "sections). Both oracle-wavelet (KnownW, upper bound) and blind "
                        "statistical-wavelet (BlindStat) runs were recorded separately so the two "
                        "conditions are never mixed (Table [tref:tab_7_2] and Figure "
                        "[ref:fig_syn_01]).",
                    ),
                    ("table", "tab_7_2"),
                    ("figure", "fig_syn_01"),
                    (
                        "p",
                        "Two clear patterns stand out. On in-domain Track A, the frozen U-Net "
                        "already starts close to the data limit (reflectivity r = 0.7116, broadband "
                        "seismic r = 0.8801), so Stage 5 v2 KnownW adds a modest gain in "
                        "reflectivity correlation (+0.0039, 95% bootstrap CI -0.0025 to +0.0102) "
                        "while clearly improving broadband seismic SNR (+0.77 dB, 6.31 to 7.08 dB), "
                        "60-95 Hz coherence (0.7044 to 0.7207), and forward reconstruction NRMSE "
                        "(0.3690 to 0.2886). Under blind statistical wavelet estimation on Track A, "
                        "reflectivity correlation drops slightly (-0.0070 vs frozen U-Net) even "
                        "though forward reconstruction NRMSE still improves markedly (0.2859). "
                        "This reminds us that lower forward misfit alone does not guarantee better "
                        "reflectivity when the estimated wavelet differs slightly from truth.",
                    ),
                    (
                        "p",
                        "On cross-domain Track B, where the frozen U-Net faces geology outside its "
                        "training distribution, the benefit of physics-guided inversion becomes "
                        "much larger. KnownW lifts reflectivity correlation from 0.4708 to 0.5376 "
                        "(all 30 models improved), raises reflectivity SNR from -3.15 dB to +1.53 dB, "
                        "reduces false peaks from 39.50 to 2.52 per trace, and improves broadband "
                        "seismic correlation from 0.7358 to 0.8215. Even BlindStat delivers clear "
                        "cross-domain gains (reflectivity r = 0.5185, SNR +0.80 dB, broadband "
                        "r = 0.8003, SNR 5.23 dB), confirming that enforcing forward physics helps "
                        "the network recover when data shift away from its training set.",
                    ),
                    ("figure", "fig_syn_02"),
                    ("figure", "fig_syn_03"),
                    (
                        "p",
                        "Figures [ref:fig_syn_02] through [ref:fig_syn_05] inspect single-trace "
                        "alignment, frequency-band coherence, amplitude distribution, and "
                        "uncertainty calibration. On single traces (Figure [ref:fig_syn_02]), "
                        "reflector timing and polarity align tightly with ground truth, while "
                        "absolute peak amplitudes are moderately shrunk compared to exact raw "
                        "spikes because regularization damps extreme amplitudes inside noise. "
                        "Figure [ref:fig_syn_03] confirms that high-frequency coherence above 60 Hz "
                        "tracks clean target seismic faithfully without inventing unstable energy. "
                        "Figure [ref:fig_syn_04] compares weak, moderate, and strong reflector "
                        "distributions, and Figure [ref:fig_syn_05] verifies that higher "
                        "estimated uncertainty and lower confidence score genuinely coincide with "
                        "larger true reflectivity errors.",
                    ),
                    ("figure", "fig_syn_04"),
                    ("figure", "fig_syn_05"),
                    (
                        "p",
                        "Figure [ref:fig_syn_06] summarizes the 1,120 controlled thin-bed wedge "
                        "tests (Track C) across separations from 4 to 32 ms. Using the well-based "
                        "wavelet (PG-Well), minimum resolvable separation tightens from 16 ms "
                        "(original) and 20 ms (frozen U-Net) down to 12 ms, while SNR rises from "
                        "3.80 dB and 1.68 dB to 7.61 dB. Using the broader statistical wavelet "
                        "(PG-Stat), minimum separation improves from 12 ms to 8 ms and SNR rises "
                        "from 7.95 dB and 3.05 dB to 10.48 dB. False peaks drop from 2.14 per "
                        "trace in original seismic to 0.51 (PG-Well) and 0.65 (PG-Stat).",
                    ),
                    ("figure", "fig_syn_06"),
                ],
            },
            {
                "title": "Stage 5 v2 Implementation Fixes: Boundary and Clipping Ablations",
                "blocks": [
                    (
                        "p",
                        "Independent review of the initial Stage 5 v1 solver caught two coding "
                        "defects: sliced boundary regularization leaving 60 ms unregularized top "
                        "and bottom collars, and +/-5.0 RMS hard clipping flattening bright gas "
                        "anomalies. Tables [tref:tab_7_3] and [tref:tab_7_4] document the exact "
                        "improvements after correcting both defects in Stage 5 v2.",
                    ),
                    ("table", "tab_7_3"),
                    (
                        "p",
                        "In Stage 5 v1 on F3 IL 362, the top 0-64 ms reflectivity collar inflated "
                        "to RMS 1.8641 under PG-Well, which is 6.6 times the aligned frozen 4C "
                        "prior (0.2830). Enabling full-domain regularization plus tapered-edge "
                        "temporal TV in Stage 5 v2 cuts that collar 8.0-fold down to 0.2331 "
                        "(7.2-fold on PG-Stat, 1.7241 to 0.2406). In the muted seabed interval, "
                        "peak enhanced seismic amplitude drops 7.8-fold (4.8615 to 0.6232) and RMS "
                        "drops 14.7-fold (1.5243 to 0.1037), while the artificial step kink at "
                        "64 ms falls 12.3-fold (2.154 to 0.175). Interior metrics remain unchanged "
                        "to four decimals (r = 0.9563), confirming that edge stabilization does "
                        "not blur real geology. On a separate synthetic zero-collar check, edge "
                        "RMS fell 34-fold (0.1672 to 0.0049).",
                    ),
                    ("table", "tab_7_4"),
                    (
                        "p",
                        "Removing hard +/-5.0 RMS clipping in favor of unclipped scaling (no_clip) "
                        "also gave clean numerical gains without stability problems (zero non-finite "
                        "values, identical max gradient norm 0.0014 on S1 and 0.0012 on S2). On "
                        "bright reflectors exceeding 5 times survey RMS, amplitude ratio recovers "
                        "from 0.8568 to 0.9918 for PG-Well (enhanced NRMSE drops 38.8%, from "
                        "0.2314 to 0.1417; reconstruction NRMSE drops 49.2%, from 0.2384 to 0.1210). "
                        "For PG-Stat, bright-reflector amplitude ratio rises from 0.8321 to 0.9718, "
                        "with enhanced NRMSE falling 59.0% (0.2131 to 0.0873) and reconstruction "
                        "NRMSE falling 60.0% (0.1734 to 0.0693).",
                    ),
                ],
            },
            {
                "title": "Real F3 Results: Inline 362, 12-Inline Sample, and 3D Sub-Volume",
                "blocks": [
                    (
                        "p",
                        "With Stage 5 v2 locked, we evaluated real F3 seismic across Inline 362, "
                        "12 evenly spaced survey inlines, and a contiguous 32-inline 3D sub-volume "
                        "(IL 352-372, processed in overlapping chunks without boundary seams). "
                        "Table [tref:tab_7_5] collects the unified quantitative results across all "
                        "metric groups, keeping wrong-polarity control (S5) visible as a "
                        "falsification check.",
                    ),
                    ("table", "tab_7_5"),
                    ("figure", "fig_f3_01"),
                    (
                        "p",
                        "Figure [ref:fig_f3_01] compares original seismic, polarity-aligned frozen "
                        "U-Net, PG-Well, and PG-Stat enhanced seismic along IL 362 under identical "
                        "symmetric amplitude clips. Both Stage 5 v2 outputs sharpen dipping "
                        "clinoforms and preserve lateral continuity without introducing checkerboard "
                        "tile artifacts. Across 12 survey-wide inlines (Figure [ref:fig_f3_02]), "
                        "PG-Well narrows mean autocorrelation FWHM from 7.12 ms to 6.53 ms and "
                        "raises centroid frequency from 45.76 Hz to 49.86 Hz while holding forward "
                        "reconstruction correlation steady at 0.956 (0.989 for PG-Stat) with zero "
                        "energy above 125 Hz on every tested inline.",
                    ),
                    ("figure", "fig_f3_02"),
                    ("figure", "fig_f3_03"),
                    (
                        "p",
                        "The 3D sub-volume check across IL 352-372 (Figure [ref:fig_f3_03]) "
                        "confirms that independent 2D inline processing stays coherent in the "
                        "orthogonal crossline direction. Adjacent crossline correlation actually "
                        "increases from 0.8604 (original) to 0.9112 (PG-Well) and 0.9108 (PG-Stat), "
                        "adjacent inline correlation rises from 0.8631 to 0.8944 and 0.8980, and "
                        "3 x 3 3D semblance rises from 0.8175 to 0.8527 and 0.8576. Per-inline RMS "
                        "coefficient of variation remains tiny (0.0076 for PG-Well and 0.0069 for "
                        "PG-Stat, vs 0.0043 in the original cube).",
                    ),
                    ("figure", "fig_f3_04"),
                    ("figure", "fig_f3_05"),
                    ("figure", "fig_f3_06"),
                    (
                        "p",
                        "Figure [ref:fig_f3_04] zooms into the Eridanos clinoform package near well "
                        "F02-1 (700-1250 ms, XL 310-560), where foreset pinch-outs and closely "
                        "spaced horizons show clearer peak-trough separation in PG-Well and PG-Stat. "
                        "Figure [ref:fig_f3_05] shows that spectral energy stays strictly below "
                        "125 Hz while four-well coherence strengthens in the 60-95 Hz band for "
                        "PG-Well. Figure [ref:fig_f3_06] verifies that high-amplitude gas "
                        "anomalies above 5 times RMS are retained cleanly (0.992 amplitude ratio "
                        "for PG-Well, 0.972 for PG-Stat) rather than being clipped or inflated.",
                    ),
                ],
            },
            {
                "title": "Dual Outputs, Uncertainty Maps, and Polarity Control",
                "blocks": [
                    (
                        "p",
                        "Figures [ref:fig_f3_07] through [ref:fig_f3_09] illustrate the practical "
                        "value of separating sparse reflectivity from band-limited enhanced seismic "
                        "and mapping confidence explicitly. On IL 362 (Figure [ref:fig_f3_07]), "
                        "R_est gives sharp candidate interfaces for stratigraphic interpretation, "
                        "while S_enh remains smooth, continuous, and Nyquist-bounded for structural "
                        "display and well-tie comparison. The uncertainty map (Figure "
                        "[ref:fig_f3_08]) concentrates higher sigma_R inside steeply dipping, "
                        "faulted, and low-SNR deep zones where wavelet phase changes shift peak "
                        "locations most strongly.",
                    ),
                    ("figure", "fig_f3_07"),
                    ("figure", "fig_f3_08"),
                    ("figure", "fig_f3_09"),
                    (
                        "p",
                        "Figure [ref:fig_f3_09] displays the resulting confidence score and binary "
                        "mask. Under reversed polarity, PG-Well retains 45.0% interior coverage "
                        "(98.4% of strong reflectors, mean confidence 0.545 inside mask vs 0.190 "
                        "outside) and PG-Stat retains 52.7% coverage (98.9% of strong reflectors, "
                        "0.614 vs 0.203). By contrast, when fed the wrong normal-polarity control "
                        "(S5), the solver's mask coverage collapses to 0.01% (0.0% strong-reflector "
                        "retention), giving an automatic, label-free warning that the assumed "
                        "polarity disagrees with the neural prior and data.",
                    ),
                ],
            },
            {
                "title": "Independent Four-Well Ties and Geological Zone Audit",
                "blocks": [
                    (
                        "p",
                        "Table [tref:tab_7_6] and Figure [ref:fig_f3_10] report seismic-to-well "
                        "correlations across all four F3 wells over 600-1300 ms, listing both "
                        "OpendTect TDR (TDR-B) and checkshot-drift TDR (TDR-A). Critically, the "
                        "column S1 LOWO evaluates each well using a wavelet fitted strictly on the "
                        "other three wells, preventing target-well leakage.",
                    ),
                    ("table", "tab_7_6"),
                    ("figure", "fig_f3_10"),
                    (
                        "p",
                        "Under TDR-B, PG-Well raises the four-well mean correlation from 0.3758 "
                        "(original) and 0.3616 (aligned frozen 4C) to 0.3948 (full) and 0.3914 "
                        "(strictly blind LOWO). Gains occur on F02-1 (0.3677 to 0.4154 blind / "
                        "0.4261 full), F03-4 (0.5040 to 0.5202 blind), and F06-1 (0.4184 to 0.4594 "
                        "full), while F03-2 stays nearly flat (0.2129 to 0.2112 blind). In the "
                        "critical 60-95 Hz band, PG-Well lifts four-well TDR-B coherence from "
                        "0.2436 (original) and 0.2306 (frozen 4C) to 0.3047 (+0.061 over original). "
                        "Under TDR-A, however, correlations are much weaker and noisier: mean r "
                        "falls from 0.1493 to 0.1282 (LOWO) / 0.1143 (full) for PG-Well, while "
                        "PG-Stat edges slightly up to 0.1583. That split directly reflects the "
                        "unresolved checkshot zigzags and F03-4 datum mismatch documented in "
                        "Chapter 4.",
                    ),
                    (
                        "p",
                        "Across three distinct geological zones on IL 362 (Table [tref:tab_7_7] "
                        "and Figure [ref:fig_f3_11]), Stage 5 v2 preserves dip orientation strongly "
                        "(0.921-0.965 for PG-Well, 0.983-0.991 for PG-Stat) and keeps fault and "
                        "discontinuity positions much closer to the original seismic than the "
                        "frozen U-Net alone. For example, in the eastern faulted zone, discontinuity "
                        "correlation rises from 0.663 (frozen 4C) to 0.797 (PG-Well) and 0.902 "
                        "(PG-Stat), and fault-edge contrast rises from 0.441 to 0.681 and 0.737. "
                        "The deep Zechstein salt-deformed interval remains the hardest region, "
                        "where attenuated frequencies drop the original centroid to 31.22 Hz and "
                        "lateral correlation drops near 0.77-0.79.",
                    ),
                    ("table", "tab_7_7"),
                    ("figure", "fig_f3_11"),
                ],
            },
            {
                "title": "Stress Testing and Falsification Boundaries (24-Case Suite)",
                "blocks": [
                    (
                        "p",
                        "Knowing where an algorithm fails matters as much as knowing where it "
                        "succeeds. Figure [ref:fig_f3_12] and Table [tref:tab_7_8] summarize the "
                        "24-case stress and falsification suite built to probe noise floors, weak "
                        "reflectors, phase mismatch, spectral attenuation mismatch, collar events, "
                        "faults, steep dips, and colored high-frequency noise.",
                    ),
                    ("table", "tab_7_8"),
                    ("figure", "fig_f3_12"),
                    (
                        "p",
                        "Overall, 18 of 24 cases pass or improve substantially (including 4 ms "
                        "sub-tuning clean separation, 8 ms asymmetric beds, 25x RMS single-trace "
                        "spikes, 12 ms sharp vertical faults, steep 2 ms/trace dips, and 6 dB "
                        "colored HF noise). Five cases fail the 2 dB threshold, defining clear "
                        "physical operating limits: severe noise (0 dB SNR), very weak reflectors "
                        "(0.15x next to 1.0x), large unmodeled phase errors (+60 and +90 degrees), "
                        "and strong deep spectral mismatch (15 Hz wavelet inverted with 35/60 Hz "
                        "wavelets). The remaining case (F09_collar) confirms that true reflectors "
                        "placed right inside the 60 ms muted edge collar lose SNR (9.11 to 7.25 dB) "
                        "because the data taper deliberately zeroes the collar.",
                    ),
                ],
            },
            {
                "title": "Non-Stationary Hybrid-Q Evaluation on Real F3",
                "blocks": [
                    (
                        "p",
                        "The isolated Hybrid-Q extension (E4-OneSided) was tested directly against "
                        "stationary Stage 5 v2 (E0) on full F3 IL 362 and across all four blind "
                        "LOWO wells (Table [tref:tab_7_9]). Because the smooth onset gate stays "
                        "at zero above 900 ms, shallow metrics match E0 identically (0.0000 change "
                        "in 200-600 ms). In the deep 1300-1640 ms window, Hybrid-Q pushes 60-95 Hz "
                        "enhanced seismic power from 8.5% to 14.3% (S1), lowers deep wavelet "
                        "ensemble spread sigma_wavelet from 0.2429 to 0.2305, and lifts deep "
                        "1000-1500 ms blind 60-95 Hz well coherence from 0.1165 to 0.1268 (PG-Well) "
                        "and 0.0883 to 0.1031 (PG-Stat), led by F02-1 (+0.0590 under TDR-B).",
                    ),
                    ("table", "tab_7_9"),
                    (
                        "p",
                        "At the same time, Hybrid-Q reveals an honest field-data trade-off. Deep "
                        "forward-model NRMSE increases on IL 362 (0.2656 to 0.3079 on S1; 0.1492 "
                        "to 0.1684 on S2) and on unseen inlines (0.3507 to 0.3963 across three "
                        "inlines), deep lateral reflectivity correlation dips from 0.8710 to "
                        "0.8425, and four-well OpendTect broadband correlation drops slightly from "
                        "0.3756 to 0.3711. The physical cause is straightforward: observed deep F3 "
                        "seismic still has a 36.1 Hz centroid, whereas applying Q_eff = 85.2 to "
                        "PG-Well's already low 38.1 Hz base wavelet drives the deep operator down "
                        "to 27.2 Hz, over-attenuating the forward model. For that reason, "
                        "stationary Stage 5 v2 remains our recommended production setting on F3.",
                    ),
                ],
            },
            {
                "title": "External Zero-Shot Marmousi2 Benchmark",
                "blocks": [
                    (
                        "p",
                        "Unlike real F3, where ground-truth reflectivity is unknown, Marmousi2 "
                        "provides an exact elastic model completely unseen during training. "
                        "Table [tref:tab_7_10] summarizes Track M1 (12 dB convolutional regimes "
                        "M-A, M-B, M-C) and Track M2 (University of Houston wave-equation elastic "
                        "synthetics and Kirchhoff pre-stack time-migrated seismic), while Figure "
                        "[ref:fig_marm_q70] shows the full M-B section comparison.",
                    ),
                    ("table", "tab_7_10"),
                    ("figure", "fig_marm_q70"),
                    (
                        "p",
                        "On lossless M-A (Q = inf), stationary PG and Hybrid-Q tie closely "
                        "(reflectivity r = 0.7218 vs 0.7220; broadband r = 0.9166 vs 0.9167), "
                        "confirming zero overfitting when attenuation is absent. On attenuated M-B "
                        "(Q = 70 below 1500 ms), classical sparse deconvolution without the U-Net "
                        "prior stalls at r = 0.3241 (60-95 Hz coherence -0.235). The frozen U-Net "
                        "jumps to 0.6146, stationary PG lifts this to 0.6448, and Hybrid-Q pushes "
                        "it further to 0.6648 (broadband r = 0.8381 to 0.8673, SNR 5.24 to "
                        "5.91 dB). Even without knowing the true wavelet (BlindStat), Hybrid-Q "
                        "retains nearly the same score (0.6647 vs 0.6370 stationary). In the "
                        "companion deep thin-bed test (12 dB, Q = 70), deep ACF FWHM narrows from "
                        "11.38 ms (input) to 10.81 ms (stationary) and 9.91 ms (Hybrid-Q), while "
                        "deep 12 ms same-polarity resolution rises from 0.0% (input) and 12.5% "
                        "(U-Net) to 37.5% (stationary) and 87.5% (Hybrid-Q). Uniformly attenuated "
                        "M-C (Q = 65) shows an even larger gap (0.4523 stationary to 0.4918 "
                        "Hybrid-Q, and 0.5074 with two-sided E4).",
                    ),
                    (
                        "p",
                        "Track M2 tests real wave-equation artifacts beyond convolutional modeling. "
                        "On UH SYNTHETIC_time, a single pseudo-well LSQ wavelet aligns polarity "
                        "and lag, moving correlation from -0.5123 (raw input) to 0.8900. On "
                        "Kirchhoff_PreSTM_time, quiet flanks recover well (zero-lag r = 0.6753, "
                        "best-lag 0.7243), while the heavily migrated fault core stays low "
                        "(0.1899), showing the expected limit of 1D convolutional inversion inside "
                        "steep-dip migration noise.",
                    ),
                ],
            },
            {
                "title": "Seven-Configuration MAP Loss Ablation Study",
                "blocks": [
                    (
                        "p",
                        "Finally, we ran an isolated seven-configuration ablation "
                        "(MAP_ABLATION_STUDY_2026) on Marmousi2 M-B (12 dB, known stationary "
                        "wavelet at 1150 ms) plus a secondary stability check on F3 IL 362. Every "
                        "configuration shared the exact same input, wavelet, Stage 4C warm start, "
                        "optimizer, seed, and evaluation masks, and the reference run A5 matched "
                        "unmodified Stage 5 v2 bit-for-bit (max |diff| = 0.0). Table "
                        "[tref:tab_7_11] and Figure [ref:fig_ablation] display the results.",
                    ),
                    ("table", "tab_7_11"),
                    ("figure", "fig_ablation"),
                    (
                        "p",
                        "Each term in the MAP objective displays a distinct, measurable effect. "
                        "Removing the U-Net prior (A1 data-only) causes severe noise overfitting: "
                        "reconstruction NRMSE falls to 0.1322, nearly half the Morozov noise floor "
                        "of 0.2418, degrading reflectivity correlation from the 0.6146 warm start "
                        "down to 0.5337 and inflating false peaks to 16.981 per trace (52.8% false "
                        "discovery rate). Adding the neural prior (A2) accounts for the largest "
                        "single jump (+0.1067 correlation to 0.6404, 38.8% lower MAE, and 84.6% "
                        "fewer false peaks). Adding Cauchy sparsity (A3) lifts correlation to "
                        "0.6449 and trims background MAE by 6.3% without damping bright reflectors. "
                        "Adding lateral TV (A4) trades a negligible -0.0001 correlation for higher "
                        "lateral correlation (0.6595 to 0.6800), higher fault-core correlation "
                        "(0.6295 to 0.6385), fewer false peaks (2.583 to 2.356), and the lowest "
                        "clean-seismic NRMSE (0.2123). Tapered-edge temporal TV (A5) leaves all "
                        "interior metrics identical to A4 while lowering bottom-ramp vertical "
                        "oscillation |dt R| by 26.5% on M-B and reducing F3 collar RMS by 6.6% "
                        "(top) and 7.3% (bottom).",
                    ),
                    (
                        "p",
                        "Two comparative controls give extra insight. Fixed-weight L1 sparsity "
                        "(B1, lambda = 0.15) reaches the highest global correlation (0.6535), "
                        "lowest MAE (0.003725), and fewest false peaks (2.161). However, at the "
                        "same weight of 0.15, the L1 derivative is strictly larger than the Cauchy "
                        "derivative everywhere (2.86x at R = 0.35, 122.5x at R = 30.0, and 166.7x "
                        "near zero at R = 0.003), which suppresses more of the 92% near-zero "
                        "background while reducing strong-reflector amplitude ratio (0.4097 vs "
                        "0.4174) and dropping 253 true peaks. L1 data loss (B2) slightly trails "
                        "L2 (r = 0.6406 vs 0.6448, clean NRMSE 0.2379 vs 0.2123), which agrees "
                        "with L2 being optimal for Gaussian noise. Because no impulsive "
                        "spikes were injected into M-B, B2's non-Gaussian robustness remains "
                        "untested here.",
                    ),
                ],
            },
        ],
    },
    {
        "title": "Discussion",
        "sections": [
            {
                "title": "Synthetic Ground Truth Versus Real Field Validation",
                "blocks": [
                    (
                        "p",
                        "Table [tref:tab_8_1] brings synthetic and field evidence together while "
                        "respecting the fundamental difference between them. Synthetic tracks "
                        "compare directly against exact reflectivity spikes or noise-free seismic, "
                        "whereas F3 validation can only compare against four uncertain well ties "
                        "and structural self-consistency. Reading them side by side shows a very "
                        "consistent trend: the largest gains over the frozen U-Net appear whenever "
                        "there is a domain gap (Track B, Marmousi2 M-B) or a wavelet/attenuation "
                        "mismatch (M-B and M-C with Hybrid-Q), while in-domain Track A shows "
                        "smaller gains because the neural prior already captures most of the "
                        "recoverable signal.",
                    ),
                    ("table", "tab_8_1"),
                ],
            },
            {
                "title": "Why Correlation Near 0.64 on Marmousi2 Does Not Mean Failure",
                "blocks": [
                    (
                        "p",
                        "A natural question when looking at Table [tref:tab_7_10] is why a raw "
                        "reflectivity correlation of 0.6448 against true Marmousi2 spikes looks "
                        "modest compared with seismic image correlations near 0.90. Computing a "
                        "simple spectral ceiling on the exact same M-B Full_SubSeafloor window "
                        "answers this directly. If we take the true noiseless reflectivity series "
                        "and apply a zero-phase 55 Hz low-pass filter (an oracle with zero noise "
                        "and perfect knowledge of the subsurface below 55 Hz), its correlation "
                        "against the full 250 Hz spike series is only 0.6185. A 75 Hz oracle "
                        "reaches 0.7047, and even a 100 Hz oracle reaches 0.7856.",
                    ),
                    (
                        "p",
                        "Stage 5 v2 (r = 0.6448) therefore exceeds the noiseless 55 Hz oracle "
                        "because it recovers coherent reflectivity information above 55 Hz. "
                        "Band-by-band correlations confirm this: 0.9317 in 15-55 Hz, 0.7537 in "
                        "55-80 Hz, 0.6822 in 80-100 Hz, and 0.5756 in 100-150 Hz, dropping to "
                        "0.1145 only in the unobservable 150-240 Hz band where the seismic wavelet "
                        "contains essentially no signal. Most of the remaining correlation gap "
                        "reflects the physical missing-frequency null space of band-limited "
                        "seismic, not a breakdown of the solver.",
                    ),
                ],
            },
            {
                "title": "Why the U-Net Prior Dominates Over Purely Classical Inversion",
                "blocks": [
                    (
                        "p",
                        "Both the Marmousi2 benchmark (Classical r = 0.3241 vs A5 r = 0.6448) and "
                        "the loss ablation (A1 data-only r = 0.5337 vs A2 data+prior r = 0.6404) "
                        "highlight the same practical lesson. Without a strong learned structural "
                        "prior, fitting a band-limited convolutional operator to noisy traces is "
                        "severely underdetermined: the solver puts noise energy into missing high "
                        "and low frequencies, generating false spikes across every trace. The "
                        "frozen U-Net provides multi-scale lateral context across 128 x 128 patches "
                        "that simple pointwise Cauchy or single-sample TV penalties cannot express, "
                        "steering the MAP solver out of noisy local minima while the data term "
                        "corrects wavelet mismatch and amplitude drift.",
                    ),
                ],
            },
            {
                "title": "Why Stationary Stage 5 v2 Remains Default on F3 Over Hybrid-Q",
                "blocks": [
                    (
                        "p",
                        "At first glance, the strong Marmousi2 M-B gains from Hybrid-Q might "
                        "suggest replacing stationary Stage 5 v2 on F3 immediately. Our field "
                        "results caution against doing that prematurely. On Marmousi2, the shallow "
                        "base wavelet matches the true source spectrum cleanly, so applying Q = 70 "
                        "below 1500 ms moves the modeled wavelet straight toward the true deep "
                        "spectrum. On F3, PG-Well already starts slightly low-frequency relative "
                        "to the observed deep seismic centroid (38.1 Hz vs 36.1 Hz observed deep). "
                        "Multiplying PG-Well by Q_eff = 85.2 pushes the deep model wavelet down to "
                        "27.2 Hz, creating an artificial mismatch that increases deep forward "
                        "NRMSE and weakens broadband well ties. Fixing the base-wavelet spectral "
                        "estimate should come before enabling full-strength Q compensation on F3.",
                    ),
                ],
            },
        ],
    },
    {
        "title": "Limitations and Future Work",
        "sections": [
            {
                "title": "Verified Data and Methodological Limitations",
                "blocks": [
                    (
                        "p",
                        "An honest project report must state clearly what the current data and "
                        "implementation cannot prove. The main verified limitations are:",
                    ),
                    (
                        "list",
                        [
                            "Provisional field polarity and phase: raw F3 SEG-Y polarity headers "
                            "are unset (0), the water bottom is muted above roughly 52 ms, three "
                            "of four wells lack caliper logs, no raw VSP waveforms exist, and "
                            "F03-4 has an unresolved 4.1 m KB datum conflict.",
                            "Dual TDR disagreement: OpendTect TDR (TDR-B) supports reversed "
                            "polarity and consistent LOWO ties, while raw checkshot-drift TDR "
                            "(TDR-A) contains large velocity jumps and weakens cross-well transfer.",
                            "1D normal-incidence modeling: pre-stack AVO effects, multiples, "
                            "converted waves, and steep-dip migration noise are unmodeled, as "
                            "reflected by the lower score inside the Kirchhoff PreSTM fault core "
                            "(r = 0.1899).",
                            "2D inline processing: the 3D F3 sub-volume (IL 352-372) was processed "
                            "inline by inline; although crossline continuity stayed strong, true "
                            "3D spatial regularization was not run across all 651 inlines.",
                            "Fixed-weight sparsity comparison: in the loss ablation, L1 sparsity "
                            "(B1) beat Cauchy (A5) on global correlation mainly because weight 0.15 "
                            "penalizes L1 far more strongly than Cauchy; a matched-strength Pareto "
                            "sweep has not yet been executed.",
                            "Limited fault-stick and horizon truth on F3: no interpreted 3D "
                            "horizon grids or fault sticks are stored in the project, so "
                            "structural checks rely on quantitative dip, semblance, and edge-"
                            "contrast attributes rather than manual interpreter picks.",
                        ],
                    ),
                ],
            },
            {
                "title": "Practical Future Improvements",
                "blocks": [
                    (
                        "p",
                        "Five concrete extensions follow directly from the gaps found in this "
                        "study, ordered by scientific priority:",
                    ),
                    (
                        "list",
                        [
                            "Matched-strength Cauchy vs L1 Pareto sweep and hybrid sparsity testing "
                            "on Marmousi2 and F3 to check whether a re-weighted Cauchy penalty "
                            "captures B1's background cleanup without losing bright-reflector peak "
                            "recall.",
                            "Joint spectral calibration of the base F3 wavelet and Q(t) profile so "
                            "that Hybrid-Q does not over-attenuate the deep section past the "
                            "observed 36.1 Hz deep centroid.",
                            "Wavelet-conditioned neural priors using lightweight FiLM layers "
                            "[cite:perez2018] trained across randomized phases, bandwidths, and "
                            "polarities so the initial prior adapts directly to each scenario "
                            "wavelet instead of relying only on post-hoc sign alignment.",
                            "Full 3D volume execution and 3D anisotropic structure-oriented "
                            "regularization (dip-guided TV) across the complete 651 x 951 F3 grid, "
                            "paired with multi-GPU or chunked deployment once runtime is scaled up.",
                            "Extension to pre-stack angle gathers or open multi-well datasets with "
                            "verified VSPs and caliper logs, plus impulsive-noise testing to "
                            "benchmark L1 versus Huber versus L2 data likelihoods fairly.",
                        ],
                    ),
                ],
            },
        ],
    },
    {
        "title": "Conclusion",
        "sections": [
            {
                "title": "Summary of Findings",
                "blocks": [
                    (
                        "p",
                        "We designed, debugged, and rigorously validated a hybrid seismic "
                        "resolution enhancement workflow that combines an offline synthetic-"
                        "trained U-Net prior (UNetSmall, frozen read-only after epoch 22 with "
                        "validation r = 0.6688 and held-out test r = 0.6272) with a self-supervised "
                        "physics-guided MAP inversion solver on real F3 field data. By enforcing "
                        "wavelet forward physics, propagating seven wavelet scenarios, removing "
                        "edge-slicing and amplitude-clipping bugs, and keeping sparse reflectivity "
                        "strictly separate from Nyquist-bounded enhanced seismic, the framework "
                        "avoids common failure modes seen in purely synthetic deep-learning models.",
                    ),
                    (
                        "p",
                        "Across controlled and independent tests, the main conclusions hold "
                        "consistently. First, on synthetic thin-bed benchmarks, minimum resolvable "
                        "separation improves from 16 ms to 12 ms (PG-Well) and 12 ms to 8 ms "
                        "(PG-Stat), with sharp false-peak reduction and cross-domain Track B "
                        "reflectivity correlation rising from 0.4708 to 0.5376. Second, on real "
                        "F3 data, PG-Well lifts four-well OpendTect-TDR correlation from 0.3758 "
                        "to 0.3948 (0.3914 blind LOWO), raises 60-95 Hz coherence from 0.2436 to "
                        "0.3047, preserves bright anomalies above 5 times RMS at 0.992 amplitude "
                        "ratio, improves 3D crossline continuity across IL 352-372, keeps zero "
                        "energy above 125 Hz, and cleanly flags wrong polarity via 0.01% mask "
                        "coverage. Third, on the unseen elastic Marmousi2 Q = 70 benchmark, the "
                        "framework clearly beats classical sparse deconvolution (0.6448 vs 0.3241), "
                        "and the optional Hybrid-Q branch raises reflectivity correlation to "
                        "0.6648 and deep 12 ms same-polarity resolution to 87.5%. Because Hybrid-Q "
                        "increases deep misfit on F3 due to base-wavelet spectral mismatch, "
                        "stationary Stage 5 v2 remains our recommended production model for F3.",
                    ),
                    (
                        "p",
                        "Finally, the seven-configuration MAP loss ablation confirms that the "
                        "frozen U-Net prior supplies the largest stabilizing benefit, stopping the "
                        "data-only solver from fitting noise below the Morozov floor while Cauchy "
                        "sparsity, lateral TV, and tapered-edge temporal TV each perform their "
                        "intended physical roles. Taken together, the results show that combining "
                        "modest, frozen neural priors with honest wavelet physics and uncertainty "
                        "quantification offers a practical and reproducible path for post-stack "
                        "seismic resolution enhancement.",
                    ),
                ],
            },
        ],
    },
]

APPENDIX_A = {
    "title": "Reproducibility, Data Paths, and Integrity Checks",
    "sections": [
        {
            "title": "Software Environment and Execution Determinism",
            "blocks": [
                (
                    "p",
                    "All core seismic processing, neural inference, and MAP optimization "
                    "experiments run deterministically (random seed 42) inside the repository "
                    "Python environment (Python 3.11.16, NumPy 2.4.6, SciPy 1.17.1, PyTorch "
                    "2.14.1+cpu, segyio 1.9.14, Matplotlib 3.11.2, and Pandas 3.0.6) on Linux. "
                    "Because no CUDA GPU is required, every evaluation figure and table can be "
                    "reproduced on a standard workstation CPU. Twenty protected raw datasets, "
                    "checkpoints, and validated stage scripts are tracked by SHA-256 digests "
                    "in notebooks/stage6_synthetic_validation/manifests/"
                    "protected_files_sha256_before.json and remained unmodified (20/20 intact) "
                    "across all post-Stage-5 experiments.",
                ),
            ],
        },
        {
            "title": "Authoritative Repository Layout",
            "blocks": [
                (
                    "p",
                    "Table [tref:tab_a_1] lists the main folders, scripts, checkpoints, and "
                    "frozen archives referenced throughout this report. Earlier exploratory "
                    "notebooks are preserved in archive folders rather than deleted, and the "
                    "original December 13, 2026 report remains untouched inside "
                    "reports/Final_Project_Report/.",
                ),
                ("table", "tab_a_1"),
            ],
        },
        {
            "title": "Key Stage 5 v2 Default Parameters",
            "blocks": [
                (
                    "p",
                    "For quick verification, the locked production defaults in "
                    "physics_guided_model_v2.py are: patch size 128 x 128 with stride 64 and "
                    "Hann floor 0.05; global F3 survey RMS constant 2482.72 with unclipped "
                    "input scaling (no_clip); wavelet length 61 samples (c = 30, 2 ms grid, "
                    "unit mean amplitude over 15-55 Hz); target broadband Ormsby wavelet "
                    "6-12-78-96 Hz; Adam optimizer (lr = 0.04, betas = (0.9, 0.999), "
                    "110 iterations, warm start R = R_p); loss weights lambda_data = 1.0, "
                    "lambda_prior = 0.35, lambda_sparse = 0.15 (Cauchy sigma_s = 0.35), "
                    "lambda_TVx = 0.08, lambda_TVt = 0.25 (edge-only, eps_tv = 1e-4); and "
                    "data cosine taper ramp = 16 samples.",
                ),
            ],
        },
    ],
}
