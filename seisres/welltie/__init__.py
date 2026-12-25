"""Seismic-well tie and wavelet calibration for post-stack seismic.

This subpackage replaces the ad-hoc helper cells of the F02-1 well-tie notebooks
with one tested implementation that every well uses.

Modules
-------
io          read LAS / checkshot / track / marker / OpendTect / staged seismic inputs (explicit units)
logqc       log quality flags (non-measured sonic, washout, implausible density), AI and reflectivity
timedepth   checkshot knots, sonic integration, drift-corrected time-depth relation and its QC
reflectivity  depth-interface reflectivity -> seismic time grid (bin-sum with coverage) and aliasing check
wavelet     statistical wavelet, spectra, band and phase summaries, phase rotation
tie         penalised least-squares wavelet, purged blocked / nested CV, scans with scan-aware nulls
gate        explicit, documented calibration decision gate
pipeline    configuration and the per-well analysis used by the notebook and the multi-well runner
"""

from seisres.welltie.pipeline import WellTieConfig, analyze_well, load_config, well_sources

__all__ = ["WellTieConfig", "analyze_well", "load_config", "well_sources"]
