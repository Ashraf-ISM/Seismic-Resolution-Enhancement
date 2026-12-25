"""Abstract, keywords, and Chapters 1-5 in simple, natural academic English.

Block schema:
  ("p", text)
  ("eq", latex_ascii, unicode_word, label)
  ("list", [item1, item2, ...])
  ("table", table_key)
  ("figure", figure_key)
Citations inside prose use [cite:key] or [cite:k1,k2].
Cross-references use [ref:fig_key] / [tref:tab_key] / [eref:eq_label].
No inline bold tags are used inside body prose.
"""

ABSTRACT_PARAGRAPHS = [
    (
        "Seismic reflection data recorded offshore are naturally band-limited. Thin "
        "geological beds whose thickness falls below the tuning threshold interfere "
        "with one another, so interpreters cannot easily separate their top and base "
        "reflections. Classical deconvolution tries to recover a sharper reflectivity "
        "series, yet it tends to boost high-frequency noise when the signal-to-noise "
        "ratio is low. Supervised deep learning can learn sharp mappings on synthetic "
        "data, but networks trained only on synthetic sections often break down when "
        "applied to real field surveys because of differences in noise, wavelet shape, "
        "polarity, and attenuation."
    ),
    (
        "In this project, we test a hybrid workflow on the public Netherlands F3 "
        "offshore 3D seismic survey. A compact 2D U-Net (UNetSmall, 483,153 parameters) "
        "is trained offline using synthetic sections generated from relative geological "
        "time (RGT) models with faults, folds, colored noise, and anelastic Q attenuation. "
        "Its weights are then frozen so that no field seismic data or well logs are used "
        "for network retraining. On real seismic data, the network output acts only as a "
        "structural prior inside a physics-guided maximum-a-posteriori (MAP) inversion "
        "solver that enforces wavelet convolution consistency, heavy-tailed Cauchy "
        "sparsity, lateral total variation, and tapered-edge temporal total variation. "
        "Because well-log quality and time-depth ties on F3 leave the wavelet phase and "
        "polarity only provisionally constrained, seven wavelet scenarios are propagated "
        "to quantify epistemic uncertainty instead of relying on one assumed wavelet. "
        "The solver produces two separate outputs: a signed sparse reflectivity estimate "
        "with uncertainty and confidence masks, and a band-limited enhanced seismic "
        "section restricted below the 125 Hz Nyquist limit."
    ),
    (
        "We evaluate the method across four independent checks: 90 held-out synthetic "
        "sections with paired model-level bootstrap intervals and 1,120 controlled "
        "thin-bed tests; the real F3 survey covering Inline 362, 12 evenly spaced inlines, "
        "a 32-inline 3D sub-volume (IL 352-372), four wells under leave-one-well-out "
        "testing, and a 24-case stress suite; an isolated non-stationary Hybrid-Q "
        "wavelet extension; an external zero-shot benchmark on the elastic Marmousi2 "
        "model; and a seven-configuration MAP loss ablation study. On synthetic thin beds, "
        "the minimum resolvable separation improves from 16 ms to 12 ms with the "
        "well-based wavelet (PG-Well) and from 12 ms to 8 ms with the statistical wavelet "
        "(PG-Stat). On real F3 data, PG-Well raises four-well OpendTect-TDR correlation "
        "from 0.3758 to 0.3948 (0.3914 strictly blind) and lifts 60-95 Hz well coherence "
        "from 0.2436 to 0.3047, while keeping bright anomalies above 5 times survey RMS "
        "at 0.992 amplitude ratio and zero energy above 125 Hz. On attenuated Marmousi2 "
        "(Q = 70 below 1500 ms), the optional Hybrid-Q branch raises reflectivity "
        "correlation from 0.6448 to 0.6648 and lifts deep 12 ms same-polarity bed "
        "resolution from 37.5% to 87.5%. On F3, however, Hybrid-Q raises deep forward "
        "misfit, so the stationary Stage 5 v2 solver remains our recommended production "
        "model. The loss ablation confirms that the frozen U-Net prior provides the main "
        "stabilizing effect, preventing the data-only solver from overfitting noise."
    ),
]

KEYWORDS = (
    "Seismic resolution enhancement, reflectivity inversion, physics-guided MAP "
    "optimization, self-supervised field inference, U-Net prior, wavelet uncertainty, "
    "F3 North Sea dataset, Marmousi2 benchmark."
)

CHAPTERS_1_TO_5 = [
    {
        "title": "Introduction",
        "sections": [
            {
                "title": "Background and Motivation",
                "blocks": [
                    (
                        "p",
                        "Subsurface seismic surveys are the main tool for mapping sedimentary layers, "
                        "faults, stratigraphic pinch-outs, and potential hydrocarbon reservoirs before "
                        "drilling. In a conventional post-stack seismic section, every trace is a "
                        "band-limited version of the earth reflectivity series because the seismic "
                        "source emits energy over a finite frequency range and the earth gradually "
                        "absorbs high frequencies with depth. As a result, closely spaced rock "
                        "interfaces do not appear as clean individual spikes. Their wavelets overlap "
                        "and interfere, which hides thin sand beds, shale seals, and subtle channel "
                        "boundaries.",
                    ),
                    (
                        "p",
                        "For interpreters working on offshore basins such as the Dutch North Sea F3 "
                        "block, this vertical resolution limit has direct practical consequences. "
                        "Deltaic clinoforms, thin gas-bearing sands, and dipping strata near salt "
                        "structures can fall near or below the quarter-wavelength tuning thickness "
                        "[cite:widess1973,kallweit1982]. Improving vertical resolution without "
                        "inventing fake reflectors or distorting true reflection polarity is therefore "
                        "a long-standing goal in applied geophysics.",
                    ),
                    (
                        "p",
                        "Two traditional routes exist, and both have clear weaknesses. Classical "
                        "model-based deconvolution tries to invert the convolutional forward model "
                        "directly [cite:robinson1980,sacchi1997], which works well at high "
                        "signal-to-noise ratio (SNR) but amplifies random noise and ringing when data "
                        "are noisy or the wavelet is slightly wrong. Modern supervised deep learning "
                        "offers an attractive alternative because a convolutional network can learn "
                        "to map synthetic seismograms back to sparse reflectivity spikes "
                        "[cite:ronneberger2015,wu2019]. In practice, however, purely synthetic "
                        "training leaves a domain gap. A model trained on clean, fixed-polarity "
                        "synthetic patches often produces unstable signs, clipped bright spots, or "
                        "high-frequency noise when fed real field traces.",
                    ),
                ],
            },
            {
                "title": "Problem Statement",
                "blocks": [
                    (
                        "p",
                        "Real field seismic volumes rarely have reliable dense ground-truth "
                        "reflectivity labels. In the F3 survey, only four exploration wells intersect "
                        "a grid of more than 600,000 traces. Three of those wells lack caliper logs, "
                        "the raw SEG-Y polarity headers are unset, the seabed is muted above roughly "
                        "52 ms, and the two available time-depth references disagree significantly. "
                        "Under these conditions, fine-tuning a neural network directly on well logs "
                        "risks memorizing four noisy tie locations instead of learning real seismic "
                        "physics. At the same time, trusting a single estimated wavelet ignores real "
                        "phase, polarity, and spectral uncertainty.",
                    ),
                    (
                        "p",
                        "The central problem addressed in this work is how to use a synthetic-trained "
                        "deep neural network to aid reflectivity estimation and resolution enhancement "
                        "on real field data without fine-tuning on field labels, while explicitly "
                        "enforcing forward seismic physics, preserving bright-spot amplitudes and "
                        "fault geometry, avoiding super-Nyquist artifacts, and reporting honest "
                        "uncertainty bounds where the field data cannot uniquely fix the wavelet.",
                    ),
                ],
            },
            {
                "title": "Objectives of the Study",
                "blocks": [
                    (
                        "p",
                        "The project was carried out with six concrete technical goals:",
                    ),
                    (
                        "list",
                        [
                            "Audit the raw F3 3D SEG-Y volume, four well-log suites, checkshots, and "
                            "wavelet extraction workflows to establish defensible data quality limits "
                            "and dual time-depth references.",
                            "Diagnose failure modes in earlier synthetic U-Net models (especially "
                            "negative-reflector collapse and domain mismatch) and build a polarity-"
                            "balanced, frozen neural prior trained on RGT and Q-attenuated synthetics.",
                            "Formulate a self-supervised physics-guided MAP inversion solver on field "
                            "data using seven wavelet scenarios, full-domain boundary regularization, "
                            "unclipped amplitude scaling, and separate reflectivity and seismic outputs.",
                            "Quantify uncertainty from both wavelet ambiguity and local forward misfit, "
                            "and verify that polarity controls automatically reject reversed-sign inputs.",
                            "Validate performance honestly across held-out synthetics, real F3 inlines, "
                            "a 3D sub-volume, blind leave-one-well-out ties, a 24-case stress suite, and "
                            "an external elastic benchmark (Marmousi2).",
                            "Test whether a non-stationary Hybrid-Q wavelet model improves deep F3 and "
                            "Marmousi2 results, and run a seven-configuration loss ablation to measure "
                            "the real contribution of each term in the MAP objective.",
                        ],
                    ),
                ],
            },
            {
                "title": "Scope and Report Organization",
                "blocks": [
                    (
                        "p",
                        "Every experiment in this report operates on post-stack time-migrated data "
                        "with normal-incidence convolutional modeling. Pre-stack amplitude-versus-"
                        "offset (AVO) effects, multiples, and elastic mode conversions are outside the "
                        "present solver scope, although elastic wave-equation synthetics from "
                        "Marmousi2 are used as an independent stress test. This rewritten report "
                        "incorporates corrections verified directly against project code, raw SEG-Y "
                        "headers, checkpoints, and output tables, including three completed studies "
                        "added after the December 13, 2026 draft: the non-stationary Hybrid-Q module, "
                        "the zero-shot Marmousi2 benchmark, and the seven-configuration MAP loss ablation.",
                    ),
                    (
                        "p",
                        "The rest of the report is organized as follows. Chapter 2 reviews the basic "
                        "physics of seismic resolution, wavelets, attenuation, and MAP inversion. "
                        "Chapter 3 summarizes relevant geophysical and deep-learning literature. "
                        "Chapter 4 documents the F3 survey, four wells, synthetic datasets, and "
                        "Marmousi2 data. Chapter 5 describes the full methodology, wavelet scenarios, "
                        "and Hybrid-Q extension. Chapter 6 covers the UNetSmall architecture and "
                        "training setup. Chapter 7 presents all experimental results. Chapter 8 "
                        "discusses why the method works where it does and where it struggles. "
                        "Chapter 9 states the main limitations and practical next steps. Chapter 10 "
                        "summarizes our conclusions, and Appendix A lists the repository paths and "
                        "integrity checks needed to reproduce the work.",
                    ),
                ],
            },
        ],
    },
    {
        "title": "Background and Theoretical Concepts",
        "sections": [
            {
                "title": "Convolutional Forward Model and Acoustic Impedance",
                "blocks": [
                    (
                        "p",
                        "In 1D post-stack seismic modeling, the earth is treated as a stack of "
                        "horizontal layers characterized by P-wave velocity Vp and bulk density rho. "
                        "Their product defines the acoustic impedance AI of each layer, which controls "
                        "how strongly a vertically traveling sound wave reflects at a boundary:",
                    ),
                    (
                        "eq",
                        r"AI_i = \rho_i V_{p,i}, \qquad R_i = \frac{AI_{i+1} - AI_i}{AI_{i+1} + AI_i}.",
                        "AI_i = rho_i * Vp_i,    R_i = (AI_{i+1} - AI_i) / (AI_{i+1} + AI_i)",
                        "eq:ai_refl",
                    ),
                    (
                        "p",
                        "Here R_i is the normal-incidence reflection coefficient between layer i and "
                        "the layer directly below it. Under standard normal polarity, an increase in "
                        "acoustic impedance downward produces a positive reflection coefficient and a "
                        "seismic peak; under reversed polarity (European convention), it produces a "
                        "trough. After converting depth to two-way travel time (TWT), the observed "
                        "seismic trace s(t) is commonly written as the convolution of the reflectivity "
                        "series r(t) with a seismic wavelet w(t) plus additive noise n(t) "
                        "[cite:robinson1980]:",
                    ),
                    (
                        "eq",
                        r"s(t) = (w * r)(t) + n(t) = \int_{-\infty}^{\infty} w(\tau)\, r(t - \tau)\, d\tau + n(t).",
                        "s(t) = (w * r)(t) + n(t) = integral w(tau) * r(t - tau) dtau + n(t)",
                        "eq:conv",
                    ),
                    (
                        "p",
                        "In matrix form on a discrete time grid, convolution becomes a Toeplitz "
                        "linear operator W acting on a vector r. Because w(t) acts as a band-pass "
                        "filter, both very low frequencies (below roughly 6-10 Hz) and very high "
                        "frequencies (above roughly 70-95 Hz on F3) are missing or strongly damped in "
                        "s(t). Estimating r from s is therefore an ill-posed inverse problem: many "
                        "different high-frequency spike sequences can match the same band-limited "
                        "seismic trace within the noise level.",
                    ),
                ],
            },
            {
                "title": "Vertical Resolution, Tuning Thickness, and Spectral Limits",
                "blocks": [
                    (
                        "p",
                        "Vertical resolution describes the minimum time or thickness separation at "
                        "which two closely spaced reflectors can still be seen as distinct events. "
                        "In the classic thin-bed analysis of Widess [cite:widess1973], a layer "
                        "bounded by equal and opposite reflection coefficients begins to show "
                        "constructive interference near a quarter of the dominant wavelength lambda. "
                        "For a wave with velocity v and dominant frequency f_dom, the Rayleigh "
                        "tuning thickness is:",
                    ),
                    (
                        "eq",
                        r"h_{\text{tune}} = \frac{\lambda_{\text{dom}}}{4} = \frac{v}{4 f_{\text{dom}}}, \qquad \Delta t_{\text{tune}} = \frac{1}{2 f_{\text{dom}}}.",
                        "h_tune = lambda_dom / 4 = v / (4 * f_dom),    dt_tune = 1 / (2 * f_dom)",
                        "eq:tuning",
                    ),
                    (
                        "p",
                        "Below the tuning thickness, the top and base wavelets merge into a composite "
                        "shape whose amplitude varies roughly linearly with thickness while its peak "
                        "separation stays nearly fixed [cite:kallweit1982]. For a 45 Hz dominant "
                        "frequency and a sediment velocity of 2000 m/s, tuning occurs near 11 m "
                        "(about 11 ms TWT). In practice, zero-phase Ricker or Ormsby wavelets resolve "
                        "opposite-polarity beds slightly more easily than same-polarity beds, because "
                        "two opposite spikes reinforce a sharp zero-crossing whereas two equal-sign "
                        "spikes merge into one wider lobe.",
                    ),
                    (
                        "p",
                        "A useful point that is sometimes missed in deep-learning seismic papers is "
                        "the difference between bandwidth expansion inside the true Nyquist limit and "
                        "spurious frequencies above it. A seismic dataset sampled at 4 ms cannot "
                        "represent real wavefield energy above its native Nyquist frequency of "
                        "125 Hz. Even when data are interpolated to 2 ms for finer spike placement "
                        "(a new grid Nyquist of 250 Hz), any output power sitting above 125 Hz cannot "
                        "come from the original field recording and must either be synthetic texture "
                        "or noise. Checking spectral coherence against known reflectivity and "
                        "ensuring zero super-Nyquist energy in the final enhanced seismic are "
                        "therefore essential safeguards.",
                    ),
                ],
            },
            {
                "title": "Wavelet Estimation and the Phase-Timing Trade-Off",
                "blocks": [
                    (
                        "p",
                        "Two main approaches exist to estimate a wavelet from post-stack data. "
                        "Statistical extraction assumes that reflectivity behaves like white random "
                        "noise, so the autocorrelation of the seismic trace approximates the "
                        "autocorrelation of the wavelet. Taking the square root of the smoothed "
                        "power spectrum yields a zero-phase wavelet whose amplitude spectrum matches "
                        "the seismic data [cite:robinson1980,walden1998]. This method needs no wells, "
                        "but it cannot determine wavelet phase or polarity. Worse, if real earth "
                        "reflectivity is blue (richer in high frequencies than white noise), the "
                        "statistical wavelet absorbs that spectral tilt and ends up shifted higher "
                        "in frequency than the true source wavelet.",
                    ),
                    (
                        "p",
                        "Well-based least-squares (LSQ) estimation removes the white-reflectivity "
                        "assumption by comparing well-derived reflectivity directly with nearby "
                        "seismic traces [cite:walden1998,white2003]. Over a set of wells m, we solve:",
                    ),
                    (
                        "eq",
                        r"\hat{w}_{\text{LSQ}} = \arg\min_{w} \sum_{m} \| \mathbf{R}_m w - s_m \|_2^2 + \mu \|w\|_2^2 + \gamma \| \mathbf{D}_2 w \|_2^2.",
                        "w_LSQ = argmin sum ||R_m w - s_m||^2 + mu ||w||^2 + gamma ||D2 w||^2",
                        "eq:well_lsq",
                    ),
                    (
                        "p",
                        "Here R_m is the Toeplitz convolution matrix formed from well reflectivity, "
                        "s_m is the extracted seismic trace around well m, mu controls ridge damping "
                        "for numerical stability, and gamma penalizes rough oscillations via the "
                        "second-difference matrix D_2. Well-based LSQ can recover both polarity and "
                        "phase, but only as accurately as the time-depth relationship (TDR). A small "
                        "timing error dt_TDR maps directly into a frequency-dependent phase error:",
                    ),
                    (
                        "eq",
                        r"\Delta \phi(f) = 360^\circ \cdot f \cdot \Delta t_{\text{TDR}}.",
                        "dphi(f) = 360 deg * f * dt_TDR",
                        "eq:tdr_phase",
                    ),
                    (
                        "p",
                        "At frequencies between 40 and 58 Hz, an error of only 2 to 4 ms in a "
                        "checkshot or Kelly Bushing (KB) datum corresponds to roughly 29 to 84 "
                        "degrees of apparent phase rotation. That coupling is why independent "
                        "time-depth checks and phase-uncertainty brackets are critical before "
                        "running inversion.",
                    ),
                ],
            },
            {
                "title": "Anelastic Attenuation and Constant-Q Dispersion",
                "blocks": [
                    (
                        "p",
                        "Real sedimentary rocks are not perfectly elastic. As seismic waves travel "
                        "deeper, internal friction converts high-frequency energy into heat and "
                        "gradually shifts the wavelet centroid downward. In the standard constant-Q "
                        "viscoacoustic model [cite:kolsky1956,futterman1962,kjartansson1979], a lower "
                        "quality factor Q means stronger attenuation. To satisfy causality (no energy "
                        "arriving before the wave), amplitude decay must be paired with velocity "
                        "dispersion, giving a slight phase lag across frequency:",
                    ),
                    (
                        "eq",
                        r"A(f, t) = \exp\!\left(-\frac{\pi f t}{Q}\right), \qquad \phi_Q(f, t) = \frac{2 f t}{Q} \ln\!\left(\frac{f}{f_{\text{ref}}}\right).",
                        "A(f, t) = exp(-pi * f * t / Q),    phi_Q(f, t) = (2 * f * t / Q) * ln(f / f_ref)",
                        "eq:kf_q",
                    ),
                    (
                        "p",
                        "In this Kolsky-Futterman relation, f_ref is a reference frequency near the "
                        "center of the seismic band (40 Hz in our Hybrid-Q module). Equation "
                        "[eref:eq:kf_q] explains why a single stationary wavelet can fit shallow "
                        "layers cleanly while leaving systematic low-frequency residuals at greater "
                        "travel times. However, direct inverse Q-filtering amplifies deep noise "
                        "exponentially [cite:wang2006], so attenuation compensation works best when "
                        "embedded carefully inside a regularized forward model rather than applied "
                        "as an unguarded spectral boost.",
                    ),
                ],
            },
            {
                "title": "Bayesian MAP Inversion and Plug-and-Play Neural Priors",
                "blocks": [
                    (
                        "p",
                        "Instead of treating neural prediction and physics inversion as separate "
                        "tools, we combine them through Bayesian maximum-a-posteriori (MAP) "
                        "estimation [cite:sacchi1997,venkatakrishnan2013,romano2017]. Given observed "
                        "seismic data S_obs, a scenario wavelet W_k, and an initial structural "
                        "estimate R_prior from a frozen neural network, the posterior estimate solves:",
                    ),
                    (
                        "eq",
                        r"\hat{R} = \arg\min_{R} \Big[ -\log p(S_{\text{obs}} \mid R, W_k) - \log p_{\text{NN}}(R \mid R_{\text{prior}}) - \log p_{\text{geo}}(R) \Big].",
                        "R_hat = argmin [ -log p(S_obs | R, W_k) - log p_NN(R | R_prior) - log p_geo(R) ]",
                        "eq:map_bayes",
                    ),
                    (
                        "p",
                        "Each negative log-probability term plays a clear physical role. The data "
                        "likelihood penalizes any reflectivity model whose forward convolution with "
                        "W_k disagrees with the observed seismic trace. The neural-prior term pulls "
                        "the solution gently toward the geologically coherent reflection patterns "
                        "produced by the frozen U-Net, damping high-frequency noise without "
                        "requiring field training labels. Finally, the geological prior combines "
                        "heavy-tailed Cauchy sparsity (which shrinks small background ripples while "
                        "avoiding excessive damping of bright reflectors) with anisotropic total "
                        "variation (which encourages lateral reflector continuity across neighboring "
                        "traces) [cite:rudin1992].",
                    ),
                    (
                        "p",
                        "Notice that this approach differs from standard supervised deep learning "
                        "and from full self-supervised retraining. The network weights stay frozen "
                        "at inference time; only the reflectivity section R itself is optimized to "
                        "fit the observed seismic trace under the forward physics. Because no well "
                        "logs or field reflectivity labels enter the loss function, the field "
                        "adaptation step is unsupervised (self-supervised through forward physics "
                        "consistency) and leaves the four F3 wells free for independent evaluation.",
                    ),
                ],
            },
        ],
    },
    {
        "title": "Literature Review",
        "sections": [
            {
                "title": "Classical Resolution Enhancement and Sparse-Spike Deconvolution",
                "blocks": [
                    (
                        "p",
                        "Early seismic resolution theory was shaped by Widess [cite:widess1973] and "
                        "Kallweit and Wood [cite:kallweit1982], who quantified how thin beds tune and "
                        "established practical Rayleigh and Ricker resolution limits. Classical "
                        "predictive and Wiener deconvolution [cite:robinson1980] offered fast ways "
                        "to shorten the wavelet, but they rely heavily on white reflectivity and "
                        "minimum-phase assumptions that break down in finely layered sedimentary "
                        "basins.",
                    ),
                    (
                        "p",
                        "To recover spiky reflectivity more faithfully, sparse-spike methods replaced "
                        "purely quadratic penalties with non-Gaussian priors. Sacchi [cite:sacchi1997] "
                        "introduced reweighted Cauchy-norm deconvolution, showing that a heavy-tailed "
                        "penalty suppresses background clutter while preserving strong reflection "
                        "coefficients better than quadratic damping. Velis [cite:velis2008] extended "
                        "sparse-spike inversion through stochastic optimization. In parallel, "
                        "total-variation regularization from image processing [cite:rudin1992] "
                        "became popular in geophysics because it preserves sharp lateral breaks such "
                        "as faults while smoothing flat or gently dipping layers.",
                    ),
                ],
            },
            {
                "title": "Wavelet Estimation, Well Ties, and Attenuation Modeling",
                "blocks": [
                    (
                        "p",
                        "Accurate deconvolution depends directly on knowing the wavelet. Walden and "
                        "White [cite:walden1998] analyzed seismic wavelet estimation as a noisy "
                        "input-output problem in the frequency domain, highlighting how noise in both "
                        "the seismic trace and well reflectivity biases extracted filters. White and "
                        "Simm [cite:white2003] provided practical rules for well-to-seismic ties, "
                        "emphasizing independent QC of sonic and density logs, checkshot consistency, "
                        "and caution against over-stretching logs to force high correlations.",
                    ),
                    (
                        "p",
                        "Because deeper reflections lose high frequencies through absorption, "
                        "constant-Q dispersion models developed by Kolsky [cite:kolsky1956], "
                        "Futterman [cite:futterman1962], and Kjartansson [cite:kjartansson1979] "
                        "remain standard in seismic processing. Wang [cite:wang2006] formulated a "
                        "stabilized inverse Q-filter for resolution enhancement, noting the inherent "
                        "trade-off between high-frequency recovery and noise amplification at large "
                        "travel times. Our isolated Hybrid-Q experiment builds directly on this "
                        "physical formulation while checking whether F3 deep data actually benefit "
                        "from Q compensation once real residual misfit is measured.",
                    ),
                ],
            },
            {
                "title": "Deep Learning and Plug-and-Play Priors in Geophysics",
                "blocks": [
                    (
                        "p",
                        "The U-Net encoder-decoder architecture [cite:ronneberger2015] has become a "
                        "baseline across seismic interpretation because skip connections carry sharp "
                        "local timing information from shallow encoder layers straight to the output. "
                        "To overcome the scarcity of labeled field data, Wu et al. "
                        "[cite:wu2019,wu2020] showed that diverse synthetic 3D geological models "
                        "containing folds, faults, and realistic stratigraphy allow networks trained "
                        "solely on synthetic data to generalize effectively to field volumes. We "
                        "follow that design philosophy in our Stage 4C RGT+Q synthetic generator.",
                    ),
                    (
                        "p",
                        "When transferring a pretrained network to noisy or shifted field data, "
                        "Plug-and-Play (PnP) priors [cite:venkatakrishnan2013] and Regularization "
                        "by Denoising (RED) [cite:romano2017] provide a clean mathematical bridge. "
                        "Instead of retraining the network, PnP uses a pretrained denoiser or "
                        "predictor as an implicit prior inside a classical physics-based solver. "
                        "For future work where the wavelet itself changes during inference, "
                        "Feature-wise Linear Modulation (FiLM) [cite:perez2018] offers a compact "
                        "way to condition network layers on wavelet parameters without inflating "
                        "parameter counts.",
                    ),
                ],
            },
            {
                "title": "Research Gap Addressed by This Project",
                "blocks": [
                    (
                        "p",
                        "Many published deep-learning resolution studies report visually sharp "
                        "sections or single-number training metrics without separating sparse "
                        "reflectivity from band-limited seismic, without checking super-Nyquist "
                        "artifact energy, or without propagating wavelet phase and polarity "
                        "uncertainty on real wells. In addition, synthetic-to-field transfer is "
                        "often tested on only one benchmark or lacks ablation controls showing "
                        "whether physics terms actually help over the neural prior alone. This "
                        "project addresses those gaps directly by combining frozen synthetic "
                        "pretraining, scenario-based MAP inversion, dual-output synthesis, honest "
                        "well-tie uncertainty reporting, an external elastic benchmark (Marmousi2 "
                        "[cite:martin2006]), and a reproducible loss ablation.",
                    ),
                ],
            },
        ],
    },
    {
        "title": "Study Area and Datasets",
        "sections": [
            {
                "title": "Netherlands Offshore F3 3D Seismic Survey",
                "blocks": [
                    (
                        "p",
                        "The primary field dataset is the public F3 block from the Dutch sector of "
                        "the North Sea [cite:f3dataset], provided by dGB Earth Sciences through "
                        "OpendTect. It covers an offshore Cenozoic deltaic system characterized by "
                        "prograding Eridanos clinoforms in the upper and middle interval "
                        "(600-1250 ms), localized bright gas anomalies and minor faulting "
                        "(500-1050 ms), and deeper Zechstein salt-diapir deformation "
                        "(1300-1640 ms). Because the survey is open and well studied, it provides "
                        "a realistic testbed for thin-bed imaging, bright-spot preservation, and "
                        "structural continuity.",
                    ),
                    (
                        "p",
                        "Rather than relying on previously copied metadata, we audited the raw "
                        "SEG-Y file (Seismic_data.sgy) programmatically using segyio. Table "
                        "[tref:tab_4_1] lists the verified geometry, sample format, missing-trace "
                        "locations, and amplitude statistics. One minor correction worth recording "
                        "is the sample format: earlier drafts wrote 'IBM/int16', whereas the raw "
                        "SEG-Y header explicitly specifies format code 3 (16-bit signed integer, "
                        "int16). Another key operational detail is that 18,586 grid nodes (3.00%) "
                        "are missing, all in the northern inlines IL 701-750, which includes well "
                        "F03-2 on IL 722.",
                    ),
                    ("table", "tab_4_1"),
                ],
            },
            {
                "title": "Well Logs, Checkshots, and Data-Quality Constraints",
                "blocks": [
                    (
                        "p",
                        "Four exploration wells intersect the F3 seismic cube: F02-1, F03-2, F03-4, "
                        "and F06-1. Direct inspection of the supplied LAS files, checkshot text "
                        "tables, well markers, and OpendTect wavelet metadata revealed several "
                        "practical limitations that shape how field validation must be interpreted "
                        "(Table [tref:tab_4_2]). In particular, only F02-1 includes a caliper curve "
                        "(CALI), where washout quality control retains 48.6% of log samples as good. "
                        "The other three wells lack caliper and density-correction logs, and no raw "
                        "VSP waveform recordings are available in the dataset.",
                    ),
                    ("table", "tab_4_2"),
                    (
                        "p",
                        "Two timing issues required explicit handling before computing well ties. "
                        "First, in F06-1 the logs extend to 1700 m depth, while the checkshot file "
                        "stops at 1261.34 m (1221 ms). Extrapolating below the deepest checkshot "
                        "knot earlier caused 8-12 ms misalignment on deeper strong reflectors; "
                        "truncating logs at the checkshot bound removes 2,924 extrapolated samples "
                        "in F06-1 and 1,384 in F03-2. Second, F03-4 contains an unresolved 4.1 m "
                        "Kelly Bushing (KB) datum mismatch between its LAS header (30.0 m) and its "
                        "checkshot/.wlt files (34.1 m), which translates to roughly 4 ms of shift.",
                    ),
                    (
                        "p",
                        "Even inside checkshot-bounded intervals, the raw checkshot tables show "
                        "irregular velocity jumps of 18-25 ms between neighboring knots, whereas "
                        "the stored OpendTect .wlt time-depth curves follow smooth unstretched sonic "
                        "integration over 600-1300 m. Because we cannot prove which curve is exact "
                        "without raw VSP picks, every real-well evaluation in this report presents "
                        "both time-depth relationships side by side: checkshot-drift TDR (TDR-A) "
                        "and OpendTect TDR (TDR-B).",
                    ),
                ],
            },
            {
                "title": "Synthetic Training and Validation Datasets",
                "blocks": [
                    (
                        "p",
                        "Three distinct synthetic datasets are used in the project so that model "
                        "pretraining, in-domain testing, and cross-domain testing remain clearly "
                        "separated. For Stage 4C pretraining, a deterministic RGT+Q generator "
                        "(seismic_synth.py) creates 400 training sections (seeds 2,000,000-2,000,399, "
                        "giving 2,400 patches of 128 x 128 samples at 2 ms) and 100 validation "
                        "sections (seeds 500,000-500,099). Each section models dense layered "
                        "reflectivity with folding, faulting, colored noise, a 30% chance of "
                        "non-stationary Q attenuation, and F3-matched high-cut corners between "
                        "58 and 72 Hz. No F3 traces or well logs enter this generator.",
                    ),
                    (
                        "p",
                        "For independent Stage 6 synthetic ground-truth validation, we use two "
                        "non-overlapping test collections plus a controlled thin-bed benchmark. "
                        "Track A holds 50 fresh in-domain RGT+Q models with seeds disjoint from "
                        "training and validation. Track B holds 30 cross-domain sections drawn from "
                        "the earlier sparse 6.4.1 geological generator (different reflectivity "
                        "statistics and layer spacing) to measure transfer outside the training "
                        "distribution. Track C reuses 1,120 controlled two-reflector thin-bed tests "
                        "spanning separations from 4 to 32 ms across multiple noise levels, "
                        "polarities, and amplitude ratios.",
                    ),
                ],
            },
            {
                "title": "External Elastic Benchmark: Marmousi2",
                "blocks": [
                    (
                        "p",
                        "To test whether our frozen F3-oriented workflow generalizes to a totally "
                        "different geological structure, we added the public Marmousi2 elastic "
                        "model [cite:martin2006] (CC BY 4.0). The native depth model spans 17 km "
                        "horizontally by 3.5 km vertically on a 1.25 m grid and includes steep "
                        "thrust faults, gas-sand channels, thin shales, and a deep high-velocity "
                        "flank. Using exact vertical travel-time integration dt = 2*dz/Vp, the model "
                        "was converted to two-way time at 2 ms sampling and 25 m trace spacing, "
                        "producing a 1061 x 681 section (560-2680 ms, 0-17 km).",
                    ),
                    (
                        "p",
                        "Two benchmark tracks were built on Marmousi2. Track M1 generates controlled "
                        "convolutional synthetics with additive Gaussian noise at 12 dB (primary), "
                        "15 dB, and 6 dB under three attenuation regimes: M-A (lossless, Q = inf), "
                        "M-B (piecewise Q = 70 below 1500 ms with gain balancing, matching an "
                        "attenuated deep basin), and M-C (uniform Q = 65 at true amplitude). Track "
                        "M2 runs zero-shot inference directly on the original University of Houston "
                        "elastic time synthetics (SYNTHETIC_time) and Kirchhoff pre-stack time-"
                        "migrated seismic (Kirchhoff_PreSTM_time), which contain real wave-equation "
                        "diffractions, migration noise, and phase differences absent from our "
                        "training generator.",
                    ),
                ],
            },
        ],
    },
    {
        "title": "Methodology",
        "sections": [
            {
                "title": "End-to-End Hybrid Workflow",
                "blocks": [
                    (
                        "p",
                        "Figure [ref:fig_workflow] summarizes the complete workflow from synthetic "
                        "pretraining to field inference and evaluation. The design separates two "
                        "stages deliberately. Stage A runs offline on synthetic data only and "
                        "produces a frozen UNetSmall checkpoint. Stage B runs on field seismic "
                        "without updating any neural weights: the network predicts a structural "
                        "prior using tiled Hann-window inference, and a differentiable physics-"
                        "guided MAP optimizer refines the signed reflectivity section against the "
                        "observed seismic under a chosen wavelet scenario. An optional isolated "
                        "Hybrid-Q branch replaces the stationary wavelet with a smoothly varying "
                        "time-dependent operator below 900 ms.",
                    ),
                    ("figure", "fig_workflow"),
                ],
            },
            {
                "title": "Seismic Preprocessing and Amplitude Scaling",
                "blocks": [
                    (
                        "p",
                        "Native F3 traces are sampled at 4 ms (462 samples per trace). Before "
                        "inference, each section is resampled cleanly to 2 ms (923 samples) using "
                        "polyphase anti-alias filtering (scipy.signal.resample_poly), keeping "
                        "original energy strictly below the native 125 Hz Nyquist frequency. All "
                        "wavelet comparisons and thin-bed spike placements take place on this 2 ms "
                        "grid, avoiding coarse 4 ms quantization.",
                    ),
                    (
                        "p",
                        "Rather than scaling every inline independently, all F3 inputs are divided "
                        "by a single global survey RMS constant of 2482.72 measured from a uniform "
                        "10% sample of the 600,515 live traces. Keeping one survey-wide constant "
                        "preserves true relative amplitude changes between quiet background zones "
                        "and bright gas anomalies. Earlier Stage 5 v1 scripts applied hard clipping "
                        "at +/-5.0 RMS before optimization, which flattened gas bright spots "
                        "reaching 9.6-10.5 times RMS. In Stage 5 v2, we replaced hard clipping with "
                        "unclipped scaling (no_clip), verified directly by the clipping ablation in "
                        "Chapter 7.",
                    ),
                ],
            },
            {
                "title": "Multi-Well Wavelet Calibration and Seven Scenarios",
                "blocks": [
                    (
                        "p",
                        "We extracted statistical autocorrelation wavelets across 484 seismic "
                        "traces surrounding the four wells (four 11 x 11 neighborhoods in the "
                        "600-1300 ms window) and compared them against regularized joint four-well "
                        "LSQ wavelets and a zero-phase Ricker reference (Figure [ref:fig_wavelet_comp]). "
                        "Across the four well neighborhoods, the statistical wavelets agree closely "
                        "(pairwise correlation 0.918-0.987) and match OpendTect's stored "
                        "-stat_120.wvlt (r = 0.9774), whose negative central lobe matches reversed "
                        "polarity.",
                    ),
                    ("figure", "fig_wavelet_comp"),
                    (
                        "p",
                        "However, the well-log reflectivity spectra are distinctly blue across all "
                        "four wells (spectral centroids 67.2-88.0 Hz compared to 62.5 Hz for white "
                        "reflectivity). That blue bias pulls the pooled statistical wavelet peak up "
                        "to 59.8 Hz (power centroid 44.6 Hz), whereas the regularized four-well LSQ "
                        "wavelet peaks at 35.2 Hz on the native 4 ms grid (34.6 Hz after resampling "
                        "and tapering to 2 ms; power centroid 38.1 Hz). Table [tref:tab_5_1] summarizes "
                        "the quantitative calibration checks at fixed 0 ms shift, including strictly "
                        "blind leave-one-well-out (LOWO) tests.",
                    ),
                    ("table", "tab_5_1"),
                    (
                        "p",
                        "Under OpendTect TDR (TDR-B), all four wells correlate significantly with "
                        "reversed polarity (mean r = 0.405, Fisher p = 7.02e-5), cross-well phase "
                        "clusters tightly near 175.8 degrees (Rayleigh p = 0.017), and blind LOWO "
                        "wavelets transfer cleanly to unseen wells (mean r = 0.426, pairwise "
                        "stability 0.940). Under checkshot-drift TDR (TDR-A), correlation drops to "
                        "0.155 and blind LOWO transfer fails (-0.026). Because key raw field headers "
                        "are missing and TDR-A disagrees with TDR-B, polarity and phase remain "
                        "provisional rather than certain. We therefore propagate seven explicit "
                        "wavelet configurations (Table [tref:tab_5_2]), each 61 samples long "
                        "(120 ms at 2 ms) and normalized to unit mean amplitude over 15-55 Hz. "
                        "Every wavelet sign and rotation is verified programmatically to avoid "
                        "accidental double-reversal.",
                    ),
                    ("table", "tab_5_2"),
                ],
            },
            {
                "title": "Physics-Guided MAP Optimization Formulation (Stage 5 v2)",
                "blocks": [
                    (
                        "p",
                        "For an observed seismic section S_obs of shape nt x nx and scenario "
                        "wavelet W_k of length 2c + 1 (c = 30 samples, or 60 ms half-width), we "
                        "first align input polarity using p_k in {-1, +1} and run the frozen "
                        "UNetSmall network in 128 x 128 tiles with stride 64 and Hann tapering to "
                        "form the scaled prior R_p = alpha_4C * f_theta(p_k * S_obs). Starting from "
                        "the warm-start initialization R^(0) = R_p, the Stage 5 v2 solver minimizes "
                        "five terms using Adam (lr = 0.04, 110 iterations, seed 42):",
                    ),
                    (
                        "eq",
                        (
                            r"\mathcal{L}_{\text{total}}(R) = "
                            r"\lambda_d \mathcal{L}_{\text{data}}(R) + "
                            r"\lambda_p \mathcal{L}_{\text{prior}}(R) + "
                            r"\lambda_s \mathcal{L}_{\text{Cauchy}}(R) + "
                            r"\lambda_x \mathcal{L}_{\text{TV}_x}(R) + "
                            r"\lambda_t \mathcal{L}_{\text{TV}_t}(R)."
                        ),
                        (
                            "L_total(R) = lam_d * L_data(R) + lam_p * L_prior(R) + "
                            "lam_s * L_Cauchy(R) + lam_x * L_TVx(R) + lam_t * L_TVt(R)"
                        ),
                        "eq:map_total",
                    ),
                    (
                        "p",
                        "With forward residual res_{t,x} = (W_k * R)_{t,x} - S_{obs,t,x} computed "
                        "by zero-padded 1D convolution and default weights lam_d = 1.0, lam_p = 0.35, "
                        "lam_s = 0.15, lam_x = 0.08, and lam_t = 0.25, the exact coded terms in "
                        "physics_guided_model_v2.py are:",
                    ),
                    (
                        "eq",
                        (
                            r"\mathcal{L}_{\text{data}} = \frac{1}{N_x N_t} \sum_{x=0}^{N_x-1} \sum_{t=0}^{N_t-1} w_{\text{data}}(t)\, r_{t,x}^2, \qquad "
                            r"\mathcal{L}_{\text{prior}} = \frac{1}{N_x N_t} \sum_{x=0}^{N_x-1} \sum_{t=0}^{N_t-1} (R_{t,x} - R_{p,t,x})^2,"
                        ),
                        "L_data = (1 / (Nx*Nt)) sum w_data(t) * r_{t,x}^2,    L_prior = (1 / (Nx*Nt)) sum (R_{t,x} - Rp_{t,x})^2",
                        "eq:map_dp",
                    ),
                    (
                        "eq",
                        (
                            r"\mathcal{L}_{\text{Cauchy}} = \frac{1}{N_x N_t} \sum_{x=0}^{N_x-1} \sum_{t=0}^{N_t-1} \sigma_s^2 \ln\!\left(1 + \frac{R_{t,x}^2}{\sigma_s^2}\right), \qquad "
                            r"\sigma_s = 0.35,"
                        ),
                        "L_Cauchy = (1 / (Nx*Nt)) sum sigma_s^2 * ln(1 + (R_{t,x}/sigma_s)^2),   sigma_s = 0.35",
                        "eq:map_cauchy",
                    ),
                    (
                        "eq",
                        (
                            r"\mathcal{L}_{\text{TV}_x} = \frac{1}{(N_x - 1) N_t} \sum_{x=0}^{N_x-2} \sum_{t=0}^{N_t-1} \sqrt{(R_{t,x+1} - R_{t,x})^2 + \varepsilon_{\text{tv}}}, \qquad "
                            r"\varepsilon_{\text{tv}} = 10^{-4},"
                        ),
                        "L_TVx = (1 / ((Nx-1)*Nt)) sum_{x=0..Nx-2, t} sqrt((R_{t,x+1} - R_{t,x})^2 + eps_tv),   eps_tv = 1e-4",
                        "eq:map_tvx",
                    ),
                    (
                        "eq",
                        (
                            r"\mathcal{L}_{\text{TV}_t} = \frac{1}{N_x N_t} \sum_{x=0}^{N_x-1} \sum_{t=0}^{N_t-2} w_{\text{edge}}(t) \sqrt{(R_{t+1,x} - R_{t,x})^2 + \varepsilon_{\text{tv}}},"
                        ),
                        "L_TVt = (1 / (Nx*Nt)) sum_{x, t=0..Nt-2} w_edge(t) * sqrt((R_{t+1,x} - R_{t,x})^2 + eps_tv)",
                        "eq:map_tvt",
                    ),
                    (
                        "p",
                        "Two details corrected from the earlier draft matter mathematically. First, "
                        "lateral TV averages over (N_x - 1) N_t adjacent trace pairs, not N_x N_t. "
                        "Second, the data taper w_data(t) is zero over the truncated convolution "
                        "collars [0, c) and [N_t - c, N_t), rises smoothly over 16 cosine-taper "
                        "samples, and equals 1 inside the interior. The edge temporal TV weight "
                        "acts strictly on the collar and transition ramp via the pairwise average "
                        "w_edge(t) = 1 - 0.5 * (w_data(t) + w_data(t+1)) for t = 0 to N_t - 2. "
                        "Because w_edge(t) is zero inside the interior, Stage 5 v2 suppresses edge "
                        "oscillations at the top and bottom of a section without smearing real "
                        "interior thin beds. Earlier Stage 5 v1 sliced out 30 samples from all "
                        "regularizers (slice(30, nt-30)), leaving 60 ms unregularized collars that "
                        "blew up to more than six times the prior amplitude.",
                    ),
                ],
            },
            {
                "title": "Dual Outputs, Uncertainty Quantification, and Confidence Masking",
                "blocks": [
                    (
                        "p",
                        "A common source of confusion in seismic inversion is comparing spiky "
                        "reflectivity directly against band-limited seismic. Stage 5 v2 keeps the "
                        "two physical quantities strictly separate. Output 1 is the signed sparse "
                        "reflectivity R_est estimated by the MAP solver. Output 2 is the enhanced "
                        "seismic section S_enh formed by convolving R_est with a fixed zero-phase "
                        "Ormsby target wavelet (6-12-78-96 Hz, aligned to scenario polarity p_k):",
                    ),
                    (
                        "eq",
                        r"S_{\text{enh}} = (p_k W_{\text{Ormsby}}) * R_{\text{est}}.",
                        "S_enh = (p_k * W_Ormsby) * R_est",
                        "eq:s_enh",
                    ),
                    (
                        "p",
                        "Because the high-cut taper of the Ormsby filter ends at 96 Hz, S_enh is "
                        "guaranteed to hold zero energy above the native 125 Hz Nyquist frequency. "
                        "Any resolution gain seen in S_enh comes from flattening and broadening the "
                        "usable passband rather than injecting super-Nyquist spikes.",
                    ),
                    (
                        "p",
                        "To show where R_est should be trusted, we compute a combined uncertainty "
                        "sigma_R from the spread across the six reversed-polarity wavelet scenarios "
                        "(sigma_wavelet) and the local forward-misfit spread (sigma_residual):",
                    ),
                    (
                        "eq",
                        r"\sigma_R(t, x) = \sqrt{\sigma_{\text{wavelet}}^2(t, x) + \sigma_{\text{residual}}^2(t, x)}, \qquad \text{SNR}_R = \frac{|R_{\text{est}}|}{\sigma_R + \epsilon}.",
                        "sigma_R = sqrt(sigma_wavelet^2 + sigma_residual^2),    SNR_R = |R_est| / (sigma_R + eps)",
                        "eq:unc",
                    ),
                    (
                        "p",
                        "It is important to state accurately that sigma_residual measures local "
                        "forward-misfit spread, which mixes random noise with any unmodeled "
                        "forward-operator error such as phase shift or attenuation; it is not "
                        "purely random aleatoric noise. Using local sign agreement A_sign across "
                        "the six wavelet scenarios and local normalized reconstruction error "
                        "NRMSE_loc, we compute a bounded confidence score C in [0, 1] and binary "
                        "interpretation mask R_mask:",
                    ),
                    (
                        "eq",
                        r"C = \frac{\text{SNR}_R}{\text{SNR}_R + 1.5} \cdot A_{\text{sign}} \cdot \left(0.5 + 0.5\,\text{clip}(1 - \text{NRMSE}_{\text{loc}}, 0, 1)\right).",
                        "C = (SNR_R / (SNR_R + 1.5)) * A_sign * (0.5 + 0.5 * clip(1 - NRMSE_loc, 0, 1))",
                        "eq:conf",
                    ),
                ],
            },
            {
                "title": "Optional Non-Stationary Hybrid-Q Extension (E4-OneSided)",
                "blocks": [
                    (
                        "p",
                        "Real F3 deep strata (1300-1640 ms) lose roughly 10 Hz of centroid "
                        "frequency relative to the shallow section. To test whether accounting for "
                        "attenuation helps, we built an isolated non-stationary module "
                        "(notebooks/stage5_nonstationary/) implementing the E4-OneSided Hybrid-Q "
                        "wavelet model. It leaves the shallow and upper-clinoform interval "
                        "(<= 900 ms) identical to stationary Stage 5 v2, transitions smoothly with "
                        "a C1-continuous sin^2 gate between 900 and 1100 ms, and applies causal "
                        "Kolsky-Futterman Q attenuation and dispersion (f_ref = 40 Hz) paired with "
                        "a Tikhonov-smoothed Welch residual (lambda_Q = 1.5, lambda_t = 4.0, "
                        "lambda_f = 3.0) below 1000 ms (Figure [ref:fig_nonstat_op]). On F3 IL 362, "
                        "the blind spectral-ratio estimator returns an effective Q_eff of 85.2. "
                        "Before running field tests, 10 unit checks passed including dense-matrix "
                        "equivalence, PyTorch gradcheck, stationary parity (< 1e-4), causality, "
                        "and pure-noise stability.",
                    ),
                    ("figure", "fig_nonstat_op"),
                ],
            },
            {
                "title": "Evaluation Metrics and Validation Protocol",
                "blocks": [
                    (
                        "p",
                        "Metrics are always kept inside matching physical domains. Estimated "
                        "reflectivity R_est is compared against true reflectivity (on synthetics) "
                        "or well-log reflectivity (on F3) using Pearson correlation, MAE, NRMSE, "
                        "reflectivity SNR, sign accuracy, detection precision/recall/F1, and false "
                        "peaks per trace. Band-limited enhanced seismic S_enh is compared against "
                        "clean target seismic (on synthetics) or original seismic (on F3) using "
                        "correlation, NRMSE, broadband SNR, frequency-band coherence (10-35, 35-60, "
                        "60-95, and 95-120 Hz), autocorrelation central-lobe FWHM, -6 dB bandwidth, "
                        "lateral adjacent-trace correlation, 3-trace/3x3 semblance, dip preservation, "
                        "and fault-edge contrast. On Track A and Track B synthetics, uncertainty "
                        "intervals come from paired bootstrap resampling at the independent "
                        "geological-model level (50 and 30 models), not at the pixel or trace level.",
                    ),
                ],
            },
        ],
    },
]
