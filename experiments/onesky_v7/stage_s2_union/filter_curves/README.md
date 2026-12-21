# Measured broadband throughputs

System throughputs (photon-to-electron conversion efficiency per photon: filter, optics, telescope and
detector QE) of the JWST and HST filters used by the Stage S2 SMACS fits. Wavelengths in Angstrom, two columns.
Read with `torchsky.filter_profiles.bandpass_from_transmission_file` by
`spherex_joint_operator.build_broadband_bandpass_set(curve_dir=...)`.

| File | Source |
|---|---|
| `jwst_f090w.par` ... `jwst_f444w.par` | NIRCam `nrc_plus_ote` throughputs v7, January 2025 (post-flight), JWST User Documentation |
| `jwst_f1000w.par` | MIRI end-to-end throughput per photon (ETC 4.0), JWST User Documentation |
| `acs_wfc_f435w.par`, `acs_wfc_f606w.par`, `acs_wfc_f814w.par` | ACS/WFC system throughputs, STScI ACS instrument pages (retrieved Feb 2017) |
| `wfc3_ir_f105w.par` ... `wfc3_ir_f160w.par`, `wfc3_uvis_f606w.par`, `wfc3_uvis_f814w.par` | WFC3 system throughputs, STScI WFC3 pages (UVIS: chip 1) |

The JWST files were copied on 4 Dec 2026 from the `sedpy` package (MIT licence),
`https://github.com/bd-j/sedpy/tree/main/sedpy/data/filters`, which tabulates the STScI curves unchanged
(each file keeps its original header).

The HST files were copied on 16 Dec 2026 from the same `sedpy` directory. Their names are the
instrument-qualified filter names the imaging runner uses (`ACS_WFC_F606W` finds `acs_wfc_f606w.par`), so ACS
and WFC3/UVIS F606W stay distinct.
