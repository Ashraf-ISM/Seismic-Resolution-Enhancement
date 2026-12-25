# F3 Netherlands data (staged copies)

Not version-controlled (see `.gitignore`); this README is. Source: OpendTect "F3 Demo 2023" package (CC BY-SA 3.0, dGB Earth Sciences / TerraNubis), external drive path recorded in `raw/RAW_DATA_MANIFEST.json`.

## Layout

| Path | Content | Origin |
|---|---|---|
| `raw/wells/Lasfiles/` | 2015 LAS for F02-1, F03-2, F03-4, F06-1 (RHOB kg/m³, DT µs/m, GR, AI, AI_rel, PHIE) | byte copy |
| `raw/wells/legacy_2006/` | 2006 F02-1 raw LAS **with caliper**, raw (`P-wave_1`) and corrected (`P-wave_corr`) sonic, g/cc and µs/ft; TD, markers, well track, DT_TVDSS | byte copy |
| `raw/wells/Checkshot/` | TD tables (depth MD below KB, TWT s below MSL). **Depths coincide with marker depths**; provenance unconfirmed | byte copy |
| `raw/wells/DT_model/` | sonic-derived TD tables (depth = TVDSS m, TWT ms) | byte copy |
| `raw/wells/Tops/`, `raw/wells/Track/` | formation markers (MD), well tracks (x, y, TVDSS, MD; all wells vertical) | byte copy |
| `raw/opendtect/` | OpendTect well files (`.well`, `.wlt` integrated D2T, `.csmdl`, `.wlm` markers, `.tie`), stored wavelet `stat_120.wvlt`, `survey.txt` | byte copy |
| `raw/horizons/horizon_twt_at_wells.csv` | interpreted horizon TWT at each well (within 40 m), from `Rawdata/Surface_data/*.txt` (not copied) | extracted |
| `processed/well_seismic/*_seismic_neighbourhood.npz` | 11 × 11 traces around each well + inline/crossline sections (±60 traces); `segy_and_well_location_report.json`; SEG-Y textual header | extracted from `Seismic_data.sgy` (not copied, SHA-256 recorded) |
| `processed/legacy/` | pre-audit intermediate products (NPZ/JSON/CSV) used to reproduce the old well-tie notebook | byte copy |

Raw copies are never modified. Recreate everything with `scripts/extract_f3_well_seismic.py --f3-root <F3_Demo_2023>`; the script refuses to overwrite a differing file.

## Key facts verified (2026-11-20)

* SEG-Y: 600 515 traces, IL 100–750, XL 300–1250, 462 samples, dt 4 ms, **first sample 4 ms**, int16, coordinates scaled by 1/10, ED50 / UTM 31N. SRD = MSL.
* F02-1 → IL 362 / XL 336 (3.4 m); F03-2 → 722/848 (9.6 m); F03-4 → 442/1007 (13.9 m); F06-1 → 244/387 (6.8 m).
* F03-4: first TD knot at 34.1 m while LAS/track give KB = 30 m (datum inconsistency).
