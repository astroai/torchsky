# COSMOS public metadata queries

This workflow extends the original first-page MAST prototype into a reusable
metadata-only inventory. It queries every public HST/JWST observing program and
observation date returned by the archive cone query, including later visits.
Program names are descriptive metadata, never the selection rule. Candidate
native exposures are the training inputs; drizzled, combined, and stacked
products are references. No science images, FITS headers, association files,
or calibration files are downloaded by this command.

From `torchsky-harness`, use its existing optional `test` Pixi environment
(`requests` is already present there):

```bash
pixi run -e test -- python -m torchsky_harness.archive_inventory \
  --ra-deg 150.116321 --dec-deg 2.20583 --radius-deg 0.03 \
  --product-observations-per-collection 2 \
  --output /durable/metadata/cosmos-pilot.json
```

The pilot center is a configurable planning coordinate, not a target or
catalog-name filter. A campaign survey uses `--radius-deg 1`; this searches a
one-degree **radius**, not a one-degree diameter or square. At survey scope,
increase `--max-pages` and `--max-records` deliberately if the report says it
is truncated. The defaults are 100 MAST pages of 500 rows and 20,000 CADC
planes. Full scientific evaluation and image retrieval remain separate actions.

## MAST: observations and bounded exposure lineage

`Mast.Caom.Filtered.Position` selects HST/JWST image observations with PUBLIC
rights. It imposes no proposal, date, instrument, calibration-level, or minimum
recommended-product filter. The output retains all observation metadata,
including proposals, start/end times, filters, instruments, footprints, and
release dates. It fetches every reported page until complete or the explicit
page cap. It fails closed on malformed/error responses or totals that change
during paging; rerun such queries. Completeness refers to the archive's cone
query and its metadata holdings, not proof of sky coverage or available native
science pixels. Check each retained `s_region` and eventual image WCS.

`Mast.Caom.Products` queries the first configurable number of observation IDs
per collection after sorting IDs. This small deterministic lineage sample is
**not representative of all programs, dates, bands or visits**. The observation
census and product census have separate completeness flags. Increase the
sample explicitly for acquisition planning; a report with
`product_lineage_complete=false` cannot establish a complete exposure census.
Every queried product retains `dataURI`, `obs_id`, `obsID`, `parent_obsid`,
`type`, proposal, pipeline version, and rights when the archive supplies them.
Association parents can return child products outside the pilot; validate
their footprints before acquisition. Product queries themselves also page.
Each product query has an additional four-page safety cap (2,000 metadata
lineage rows at the default page size), and reports truncation when capped.

Only public SCIENCE FITS files with recognized exposure naming conventions
receive `native_exposure_candidate`: HST RAW/FLT/FLC and exposure-named JWST
UNCAL/RATE/RATEINTS/CAL/CALINTS. These are **candidates**, not verified native
or calibrated training data. Unknown formats, missing rights, calibration
files, previews, and unfamiliar products are never promoted to training data.
HST DRZ/DRC/CRJ/CRC/SFL and JWST I2D/S3D are conservatively references even
when resampling involved a single exposure. Before acquisition, inspect the
association and header lineage, actual detector geometry, WCS, units,
photometric calibration, variance/DQ semantics, PSF evidence and exposure
timing. Multiple calibration variants of one exposure are not independent
training examples. Segmented/integration data require explicit handling.

See the official [MAST API tutorial](https://mast.stsci.edu/api/v0/MastApiTutorial.html),
[product metadata fields](https://mast.stsci.edu/api/v0/_productsfields.html),
[ACS product types](https://hst-docs.stsci.edu/acsdhb/chapter-2-acs-data-structure/2-1-types-of-acs-files),
and [JWST science data overview](https://jwst-docs.stsci.edu/accessing-jwst-data/jwst-science-data-overview).

## CFHT MegaCam: CADC footprint and raw/processed relationships

CADC identifies MegaCam exposures under instrument `MegaPrime` in collection
`CFHT`. The emitted ADQL joins `caom2.Observation` and `caom2.Plane`, uses
`INTERSECTS(position_bounds, CIRCLE('ICRS', ra, dec, radius)) = 1`, and
requires `Plane.dataRelease <= query UTC`. Null and future release dates are
excluded. Proposal and observation dates are unrestricted. Every available
calibration level is retained rather than assuming processed files are native.
Planes in a shared observation are grouped, and `provenance_inputs` is preserved.
This is container lineage; it does not prove an input/output pixel relationship.
Science-intent image planes with exposure algorithm and level 1/2 are native
candidates requiring header verification. Calibration-intent observations
are separate calibration-evidence candidates. `master_detrend` science records
remain unknown pending lineage review. Level-3+ products are references. Separate CFHTMEGAPIPE stacks
are not selected by this native-exposure query.

The TAP response must be a VOTable with TABLEDATA and valid QUERY_STATUS.
Post-table OVERFLOW and a row count reaching MAXREC both mark truncation.
This bounded synchronous query does not silently pretend to page through TAP
overflow: enlarge the explicit cap or run partitioned queries and reconcile
plane identities before claiming survey completeness. Failed HTTP or protocol
responses remain errors, never empty results.

See the official [CADC TAP examples](https://www.cadc.hia.nrc-cnrc.gc.ca/en/doc/tap/)
and [CAOM hierarchy and raw/calibrated ownership](https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/en/doc/caom2/).

## Subaru HSC and Suprime-Cam: browser-verified pilot and remaining queries

The output contains executable-in-the-browser recipes for the official
[HSC search](https://smoka.nao.ac.jp/HSCsearch.jsp) and
[SUP search](https://smoka.nao.ac.jp/SUPsearch.jsp), not a claimed automated
API result. Enter the emitted decimal RA/Dec, Equatorial J2000, Don't Resolve,
and radius in **arcminutes** (1.8 for the pilot, 60 for the campaign). Leave
date, observer, exposure, frame and proposal constraints blank. Select IMAG,
OBJECT, all filters and automatic instrument field-of-view expansion. Use
ASCII and SHOT to enumerate visits/exposures, then FRAME to obtain CCD lineage.
Record the complete form, displayed SQL, hit count, UTC retrieval time,
output, and response checksum when exporting results.

SMOKA uses cookies and JavaScript. Search returns archive/FOV-expanded
candidates requiring actual CCD footprint verification. Inspect and retain the
displayed spatial SQL rather than assuming an exact cone or square-only
search: the live Suprime-Cam query contained both a bounding box and an
expanded angular-distance condition. ASCII/HTML caps are 20,000/5,000 rows. Check reported
hits and partition date or frame ranges when capped, reconciling duplicate
frame/exposure IDs. Search returns public raw metadata; FITS retrieval requires
registration. No email requests or registration are performed here.
An HTTP-200 page can contain a query validation error; do not treat that as
an empty or complete result. A stable documented metadata API was not verified.
The observed SQL maps the OBJECT UI selection through `DATYP.DATA_TYP2` and
can still return FOCUS/FOCUSING subtypes; inspect returned types before selecting
science observations. HSC and Suprime-Cam remain required **incomplete**
inventory lanes until durable exports and individual CCD lineage are reviewed. HSC-SSP/HSCLA processed surveys do
not substitute for all-program raw HSC coverage, and stacks stay references.

Official details: [SMOKA input formats and FOV semantics](https://smoka.nao.ac.jp/help/help.jsp)
and [online help on cookies, JavaScript, and retrieval](https://smoka.nao.ac.jp/help/onlinehelp.jsp).

The [browser-observed pilot addendum](subaru_browser_summary.json) records
official form submissions checked on local date 2026-10-12. They used the
same center, 1.8-arcminute radius, FOV auto, Equatorial J2000, IMAG/OBJECT,
all filters and quality selections, and unrestricted dates. HSC reported
3,861 SHOT candidates; the ASCII page contained all 3,861 unique grouped IDs
over 2014-03-25 through 2025-03-05, with 3,621 OBJECT and 240 FOCUS/FOCUSING
rows across 22 filter labels. Suprime-Cam reported 862 shots, but only HTML
rows 1–100 were observed; its first displayed date was 2004-01-18. The addendum
retains the observed Suprime-Cam spatial SQL predicate.

These are candidate-shot counts, not native CCD counts. Full ASCII exports
were not saved durably, and the addendum has no frozen response checksum or
exact query UTC. It explicitly records browser-observed evidence and remaining
coverage limits. This correction does not alter the original frozen MAST/CADC
pilot artifact or its hash; the original embedded Subaru recipe is historical.

## Evidence and failures

The JSON records exact submitted MAST/ADQL queries, endpoint, request/response
UTC, HTTP status and SHA-256 of every successful metadata response. It retains
returned metadata, all page totals, duplicate counts and truncation flags.
Identical duplicate identities reduce completeness; conflicting duplicates
fail closed. Product identity is the combination of URI, observation ID and
parent observation ID: the same auxiliary pool artifact can legitimately
occur under several lineage parents. Repeated artifact URIs are reported
separately from duplicate lineage rows. Product query errors preserve the
independent observation census. An archive error is explicit and the CLI exits nonzero, while
independent archive lanes still run and their evidence is saved. Source URLs
are embedded in the report. Reports are timestamped snapshots, not immutable
archive guarantees. The report always has `training_ready=false`.

The implementation has mocked paging, duplicate/error, product classification,
TAP overflow/rights, cone-unit and raw/processed-lineage regression tests:

```bash
pixi run -e test -- pytest tests/test_archive_inventory.py -q
pixi run preflight
```
