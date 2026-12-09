# PhiUSIIL data dictionary and feature availability

## Source and target

Dataset: [PhiUSIIL Phishing URL (Website), UCI dataset 967](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset).
Dataset authors: Arvind Prasad and Shalini Chandra (2024). The repository
lists the dataset under the CC BY 4.0 license. The introductory paper is
Prasad and Chandra, "PhiUSIIL: A diverse security profile empowered phishing
URL detection framework based on similarity index and incremental learning,"
*Computers & Security*, DOI:
[10.1016/j.cose.2023.103545](https://doi.org/10.1016/j.cose.2023.103545).

UCI documents **235,795 instances**, **54 features**, no missing values, and
the target column `label`. Its published class mapping is:

| Original value | Meaning |
| --- | --- |
| `1` | Legitimate |
| `0` | Phishing |

The original target values are kept unchanged. Analysis code may add
`target_label` as a separate readable column. `FILENAME` is described by UCI
as a column that can be ignored; it is an identifier/other field and is not a
model input. `label` is the target and must not be used as an input.

## Conservative feature categories

These are operational categories for future availability assessment, not
claims that the dataset computes each feature in a specific way. When the
repository documentation does not fully establish provenance, the feature is
marked uncertain. “URL-only” means plausibly calculable from the supplied URL
string without resolving or fetching it; implementation and semantics still
need verification.

### A. URL-only features

- `URL`
- `URLLength`
- `NoOfSubDomain`
- `HasObfuscation`
- `NoOfObfuscatedChar`
- `ObfuscationRatio`
- `NoOfLettersInURL`
- `LetterRatioInURL`
- `NoOfDegitsInURL`
- `DegitRatioInURL`
- `NoOfEqualsInURL`
- `NoOfQMarkInURL`
- `NoOfAmpersandInURL`
- `NoOfOtherSpecialCharsInURL`
- `SpacialCharRatioInURL`
- `IsHTTPS`

The unusual source spellings `Degits`, `Degit`, and `Spacial` are retained
exactly as published.

### B. Domain/DNS-derived features

- `Domain`
- `DomainLength`
- `IsDomainIP`
- `TLD`
- `TLDLength`

Some may be parsable from a URL string; domain registration, DNS, reputation,
and resolution information would require external data or queries. Do not
assume those capabilities from their names alone.

### C. Website-content-derived features

The UCI dataset represents URLs and their corresponding webpages and states
that features are extracted from webpage source code as well as URLs. These
fields are treated as requiring page acquisition or page-derived evidence
unless feature-generation documentation proves otherwise:

- `LineOfCode`
- `LargestLineLength`
- `HasTitle`
- `Title`
- `DomainTitleMatchScore`
- `URLTitleMatchScore`
- `HasFavicon`
- `Robots`
- `IsResponsive`
- `NoOfURLRedirect`
- `NoOfSelfRedirect`
- `HasDescription`
- `NoOfPopup`
- `NoOfiFrame`
- `HasExternalFormSubmit`
- `HasSocialNet`
- `HasSubmitButton`
- `HasHiddenFields`
- `HasPasswordField`
- `Bank`
- `Pay`
- `Crypto`
- `HasCopyrightInfo`
- `NoOfImage`
- `NoOfCSS`
- `NoOfJS`
- `NoOfSelfRef`
- `NoOfEmptyRef`
- `NoOfExternalRef`

Retrieving pages carries security, privacy, and operational risk. Phase 1
never visits any submitted URL and does not execute page content.

### D. Target or identifier columns

- `label` — target; `1` means legitimate and `0` means phishing. Never an
  input feature.
- `FILENAME` — UCI marks this `Other` and says it can be ignored. Treat as an
  identifier/metadata, not a feature.

### E. Uncertain features requiring documentation

- `URLSimilarityIndex`
- `CharContinuationRate`
- `TLDLegitimateProb`
- `URLCharProb`

UCI describes several dataset fields as derived from existing features but
does not provide calculation details in the high-level variable table.
Similarity and probability fields may also rely on reference data, fitted
statistics, or dataset-construction artifacts. `TLDLegitimateProb` may
involve domain/TLD reputation sources. Verify derivation, training-time
references, and availability at inference before any future use.

## Exclusion and leakage safeguards

- Exclude `label`, `FILENAME`, and any post-analysis identifier from future
  model inputs.
- Do not treat all 54 features as extractable from a URL string. Separate
  URL-only features from domain/DNS and webpage-content-derived values.
- Investigate exact duplicate rows and repeated URLs, including conflicting
  labels, before deciding how to split or deduplicate data.
- Ensure fitted reference statistics are calculated without using evaluation
  labels or future information.
- This project phase does not train a model and does not remove duplicates.

