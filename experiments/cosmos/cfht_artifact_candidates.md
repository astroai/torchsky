# Four-plane CFHT artifact lineage

[cfht_artifact_candidates.json](cfht_artifact_candidates.json) records a
bounded CADC Artifact/Part query for only the already selected broadband u
1891408o/p and CaHK 2241196o/p planes. The response has 176 rows, no overflow,
and 16 artifacts including previews. Exactly four FITS science candidates are
retained; no CFHT file was downloaded or remote job launched:

- `cadc:CFHT/1891408o.fits.fz`: 301,098,240 advertised bytes, raw u plane.
- `cadc:CFHT/1891408p.fits.fz`: 296,147,520 advertised bytes, processed u plane.
- `cadc:CFHT/2241196o.fits.fz`: 259,620,480 advertised bytes, raw CaHK plane.
- `cadc:CFHT/2241196p.fits.fz`: 259,102,080 advertised bytes, processed CaHK plane.

The processed u artifact is a concrete first broadband ground candidate for a
later bounded transfer. Its actual headers, CCD coverage and calibration remain
unverified. Advertised sizes and archive-provided contentChecksum strings are
recorded verbatim; no local content checksum has been established for CFHT.

All four have `releaseType=data`, unset `contentRelease`, no content read
groups, and past Plane dataRelease: 2017-08-31 for the u pair, 2019-02-28 for
CaHK. Under the official [CAOM release rules](https://www.opencadc.org/caom2/),
unset artifact contentRelease inherits the plane's date for data artifacts;
these are public by release metadata. This is not a completed file-access test.

Each FITS artifact has 41 named parts, `0` through `40`, with blank part product
types. These names do not independently identify CCDs, image dimensions or
individual sky footprints; actual per-CCD header/WCS and masks require a
subsequent Torchfits inspection. The processed planes retain explicit raw-plane
provenance_inputs. Preview images are retained only in exact ignored metadata,
and are excluded from transfer candidates.

Exact submitted ADQL, UTC request/response times, response hash, schema query,
and all returned rows are preserved under the ignored artifact paths/hashes in
the manifest. No new cone census, other plane query, image transfer, scientific
fit or benchmark was performed.
