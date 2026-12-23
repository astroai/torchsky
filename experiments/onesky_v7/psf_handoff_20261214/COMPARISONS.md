# Coverage by case and tool · 14 December 2026

Audit of the [matrix](../../../../torchsky-harness/campaigns/continuous_sky/psf_comparisons.toml) against saved products with the [scorer](../../../../torchsky-harness/benchmarks/score_psf_campaign.py). There are **91 case–tool pairs** across 23 cases, 147 required tracks and 2 optional tracks. 22 scored, 127 missing, 0 invalid. Exit 1 is the incomplete-coverage signal. Missing means no accepted paired product for this track. A separate development run may exist.

A score indicates that a comparison ran. Inspect its outcome before claiming a win. Compare within the same observing protocol. A component reference, a science peer and an inspiration paper have different roles. For all observables and exact product hashes see [tracks.json](tracks.json). The [experiment inventory](EVIDENCE.md) includes work outside this matrix.

## Weak lensing

| Tool | Role | Scored | Missing |
|---|---|---|---|
| piff | science peer | known_shear ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261205_weak_lensing_piff/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261205_weak_lensing_piff/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261205_weak_lensing_piff/piff.json)), reserved_star_shapes ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261205_weak_lensing_piff/reference_reserved.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261205_weak_lensing_piff/torchsky_reserved.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261205_weak_lensing_piff/piff_reserved.json)) | — |
| psfex | science peer | — | known_shear, reserved_star_shapes |
| mccd | science peer | known_shear ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261206_mccd_synthetic/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261206_mccd_synthetic/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261206_mccd_synthetic/mccd.json)), reserved_star_shapes ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261206_mccd_synthetic/reference_reserved.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261206_mccd_synthetic/torchsky_reserved.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261206_mccd_synthetic/mccd_reserved.json)) | — |
| wavediff | science peer | known_shear ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261206_wavediff/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261206_wavediff/torchsky_shear.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261206_wavediff/wavediff_shear.json)), reserved_star_shapes ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261206_wavediff/reference_reserved.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261206_wavediff/torchsky_reserved.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261206_wavediff/wavediff_reserved.json)) | — |
| rca | science peer | — | known_shear, reserved_star_shapes |
| hsc_autoencoder_gp | science peer | — | known_shear, reserved_star_shapes |

## Extragalactic

| Tool | Role | Scored | Missing |
|---|---|---|---|
| astrophot | science peer | — | single_band_galaxy_measurements, forced_galaxy_measurements, reserved_galaxy_diagnostics |
| sourcextractorpp | science peer | single_band_galaxy_measurements ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261211_psf_galaxies/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261211_psf_galaxies/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261211_psf_galaxies/sourcextractorpp.json)) | forced_galaxy_measurements, reserved_galaxy_diagnostics |
| piff | science peer | single_band_galaxy_measurements ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261211_psf_galaxies/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261211_psf_galaxies/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261211_psf_galaxies/piff.json)) | forced_galaxy_measurements, reserved_galaxy_diagnostics |
| psfex | science peer | single_band_galaxy_measurements ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261211_psf_galaxies/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261211_psf_galaxies/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261211_psf_galaxies/psfex.json)) | forced_galaxy_measurements, reserved_galaxy_diagnostics |
| mccd | science peer | — | forced_galaxy_measurements, reserved_galaxy_diagnostics |
| wavediff | science peer | — | forced_galaxy_measurements, reserved_galaxy_diagnostics |

## Crowded field

| Tool | Role | Scored | Missing |
|---|---|---|---|
| astrophot | science peer | — | forced_blends |
| dolphot | science peer | — | forced_blends, zero_isolation, blind_source_search |
| photutils_epsf | science peer | zero_isolation ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261128_crowded/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261128_crowded/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261128_crowded/photutils_epsf.json)), blind_source_search ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261129_blind_crowded/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261129_blind_crowded/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261129_blind_crowded/photutils_epsf.json)) | forced_blends |
| shopt | science peer | — | forced_blends, zero_isolation, blind_source_search |
| hst1pass | science peer | — | forced_blends, zero_isolation, blind_source_search |
| empirical_epsf | science peer | — | forced_blends, zero_isolation, blind_source_search |
| magain | science peer | — | forced_blends, zero_isolation, blind_source_search |
| crowded_dictionary | science peer | — | forced_blends, zero_isolation, blind_source_search |
| scarlet | science peer | — | forced_blends, zero_isolation, blind_source_search |
| sourcextractorpp | science peer | — | blind_source_search |
| daophot | science peer | — | forced_blends, blind_source_search |
| dophot | science peer | — | blind_source_search |
| iraf_daophot | science peer | — | forced_blends (optional), blind_source_search (optional) |
| piff | science peer | — | forced_blends |
| psfex | science peer | — | forced_blends |
| crowdsource | science peer | — | blind_source_search |

## Surface brightness fluctuations

| Tool | Role | Scored | Missing |
|---|---|---|---|
| fast_sbf | science peer | — | masked_fluctuation_flux, fluctuation_diagnostics |

## Adaptive optics

| Tool | Role | Scored | Missing |
|---|---|---|---|
| tiptorch | science peer | — | withheld_ao_stars, extreme_ao_stars, telemetry_tiers |
| prime | science peer | — | withheld_ao_stars, extreme_ao_stars, telemetry_tiers |
| veran | science peer | — | withheld_ao_stars, telemetry_tiers |

## Direct imaging

| Tool | Role | Scored | Missing |
|---|---|---|---|
| pyklip | science peer | blind_companion_search ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261205_psf_direct_imaging/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261205_psf_direct_imaging/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261205_psf_direct_imaging/pyklip.json)) | companion_characterization |
| paco | science peer | — | blind_companion_search, companion_characterization |

## Trails

| Tool | Role | Scored | Missing |
|---|---|---|---|
| trippy_tsf | science peer | injected_trails ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261128_trails/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261128_trails/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261128_trails/trippy_tsf.json)) | ephemeris_trails, tracking_limits |
| trippy_pill | science peer | injected_trails ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261128_trails/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261128_trails/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261128_trails/trippy_pill.json)) | ephemeris_trails, tracking_limits |

## Low photon video

| Tool | Role | Scored | Missing |
|---|---|---|---|
| dancecam | science peer | — | simulated_bursts, observed_bursts_with_injections, resolution_and_cadence |
| registered_stack | science peer | simulated_bursts ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261128_video/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261128_video/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261128_video/registered_stack.json)) | observed_bursts_with_injections, resolution_and_cadence |
| lucky_imaging | science peer | simulated_bursts ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261128_video/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261128_video/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261128_video/lucky_imaging.json)) | observed_bursts_with_injections, resolution_and_cadence |
| torchmfbd | science peer | — | simulated_bursts, observed_bursts_with_injections, resolution_and_cadence |

## Optical propagation

| Tool | Role | Scored | Missing |
|---|---|---|---|
| dlux | component reference | — | common_grid |
| torchoptics | component reference | — | common_grid |
| poppy | component reference | fraunhofer_common_grid ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261201_poppy_fraunhofer_canfar/comparison/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261201_poppy_fraunhofer_canfar/comparison/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261201_poppy_fraunhofer_canfar/comparison/poppy.json)), fresnel_common_grid ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261201_poppy_fresnel/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261201_poppy_fresnel/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261201_poppy_fresnel/poppy.json)) | — |
| stpsf | component reference | — | common_grid |
| tiny_tim | component reference | — | common_grid |
| amigo | component reference | — | common_grid |

## Chromatic response

| Tool | Role | Scored | Missing |
|---|---|---|---|
| galsim | component reference | common_grid ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261202_galsim_chromatic/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261202_galsim_chromatic/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261202_galsim_chromatic/galsim.json)) | — |
| chroma | component reference | — | common_grid |
| lambda_rca | component reference | — | common_grid |

## Atmospheric field

| Tool | Role | Scored | Missing |
|---|---|---|---|
| psfent | component reference | — | common_grid |
| hcipy | component reference | common_grid ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261205_hcipy_ao/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261205_hcipy_ao/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261205_hcipy_ao/hcipy.json)) | — |
| p3 | component reference | common_grid ([reference](../../../../torchsky-harness/benchmarks/scorecards/20261205_p3_ao/reference.json) · [subject](../../../../torchsky-harness/benchmarks/scorecards/20261205_p3_ao/torchsky.json) · [comparator](../../../../torchsky-harness/benchmarks/scorecards/20261205_p3_ao/p3.json)) | — |
| oopao | component reference | — | common_grid |

## Detector response

| Tool | Role | Scored | Missing |
|---|---|---|---|
| galsim | component reference | — | common_grid |
| stpsf | component reference | — | common_grid |
| calacs_cte | component reference | — | ccd_transfer_correction |
| jwst_detector1 | component reference | — | infrared_read_ramps |
| pyxel | component reference | — | detector_defects_and_charge_history |

## Stellar psf

| Tool | Role | Scored | Missing |
|---|---|---|---|
| astrophot | component reference | — | native_calibration_stars, acs_wfc_f814w |
| autoprof | component reference | — | native_calibration_stars |
| hstpsf | component reference | — | acs_wfc_f814w |

## Galaxy profiles

| Tool | Role | Scored | Missing |
|---|---|---|---|
| autoprof | component reference | — | forced_isophotes |

## Psf posterior

| Tool | Role | Scored | Missing |
|---|---|---|---|
| hstpsf | component reference | — | acs_wfc_f814w_injections, acs_wfc_f814w_withheld_pixels |

## Structured background

| Tool | Role | Scored | Missing |
|---|---|---|---|
| astro_background_modeling | component reference | — | fixed_map_injections, refit_blended_injections |

## Extended wings

| Tool | Role | Scored | Missing |
|---|---|---|---|
| elderflower | component reference | — | common_grid |

## Spectrograph

| Tool | Role | Scored | Missing |
|---|---|---|---|
| specter | component reference | — | common_grid |

## Scanning beams

| Tool | Role | Scored | Missing |
|---|---|---|---|
| febecop | component reference | — | common_grid |

## Radio interferometry

| Tool | Role | Scored | Missing |
|---|---|---|---|
| casa | component reference | — | common_grid |
| wsclean | component reference | — | common_grid |
| ddfacet | component reference | — | common_grid |
| everybeam | component reference | — | common_grid |
| eidos | component reference | — | common_grid |
| codex_africanus | component reference | — | common_grid |
| rascil | component reference | — | common_grid |
| wgridder | component reference | — | common_grid |
| purify | component reference | — | common_grid |
| resolve | component reference | — | common_grid |
| aim_resolve | component reference | — | common_grid |
| polyclean | component reference | — | common_grid |

## Event response

| Tool | Role | Scored | Missing |
|---|---|---|---|
| marx | component reference | — | common_grid |
| saotrace_chart | component reference | — | common_grid |
| sixte | component reference | — | common_grid |
| fermitools | component reference | — | common_grid |

## Microscopy transfer

| Tool | Role | Scored | Missing |
|---|---|---|---|
| uipsf | transfer method | — | common_grid |
| chromatix | transfer method | — | common_grid |
| psf_generator | transfer method | — | common_grid |
| neural_aberration_fields | transfer method | — | common_grid |
| blind_neural_field | transfer method | — | common_grid |
| lunar | transfer method | — | common_grid |
| deepblur | transfer method | — | common_grid |

## Epsf gaussian contract

| Tool | Role | Scored | Missing |
|---|---|---|---|
| photutils | component reference | dithered_binary ([scorecard](../../../../torchsky-harness/benchmarks/scorecards/20261127_photutils_epsf.json)) | — |
