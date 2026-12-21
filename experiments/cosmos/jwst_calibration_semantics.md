# JWST calibration semantics addendum

[Machine-readable record](jwst_calibration_semantics.json) interprets the already
frozen native metadata and 25-pixel variance check. It performs no new FITS
reads, acquisition, pipeline reprocessing or science fit, and retains
`training_ready=false`. Input report hashes and exact native file/ASDF identities
are preserved. Earlier inspection records remain historical evidence.

The `pars-darkcurrentstep` CRDS lookup miss concerns a step-parameter reference.
The [pipeline 3.0 parameter-file guide](https://jwst-pipeline.readthedocs.io/en/3.0.0/jwst/stpipe/parameter_files.html)
documents coded defaults when no match exists, unless overridden. This is
distinct from the DARK data reference: actual metadata names
`jwst_nircam_dark_0344.fits` and records `dark_sub=COMPLETE`.
Together these support completed dark subtraction; the log alone does not
show absent DARK data. Actual used parameters/reference contents were not
verified. The [dark-step arguments](https://jwst-pipeline.readthedocs.io/en/stable/jwst/dark_current/arguments.html)
identify average dark current as relevant to the dark Poisson-noise contribution.
The parameter miss cannot therefore be declared scientifically inconsequential.

SCI and ERR declare `MJy/sr`; VAR extension BUNIT cards are absent. The official
[3.0 photom implementation](https://jwst-pipeline.readthedocs.io/en/3.0.0/_modules/jwst/photom/photom.html)
scales variance planes by the squared SCI/ERR conversion. Intended VAR units are
therefore dimensionally `(MJy/sr)^2`, inferred from documented pipeline
semantics rather than certified by explicit file metadata. The saved 5×5 crop
has maximum relative `ERR²` versus VAR-sum discrepancy `1.9975e-7`, consistent
with Float32 rounding there. This check establishes local algebra only.

Dark-related ramp-fit uncertainty, full-image quality/uncertainty, inter-pixel
covariance, shared calibration and independent flux/PSF/background validation
remain open. A processed NIRCam CAL countrate is not one integrated raw read;
the new independent-pixel physical-read likelihood must not be applied to it
by relabeling the product.
