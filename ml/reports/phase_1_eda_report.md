# Phase 1: Data Collection and EDA Report

## Dataset source

PhiUSIIL Phishing URL (Website), UCI Machine Learning Repository, dataset 967:
[https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset). UCI documentation says records represent URLs
and their corresponding webpages; feature construction includes both URL and
webpage source-code signals. Dataset authors: Arvind Prasad and Shalini
Chandra (2024); UCI lists the dataset under CC BY 4.0. No submitted URL was
visited by this workflow.

## Dataset dimensions and structure

- **Dataset dimensions:** 235,795 records x 55 loaded columns (54 feature columns, plus the target).
- **Data types:** 51 numeric and 4 non-numeric columns.
- **Missing values:** 0 total across 55 columns; 55 columns have none.
- **Exact duplicate rows:** 0; duplicate feature groups with conflicting target values: 0.
- **Repeated URLs:** 425 repeated URL rows; 0 URL groups have conflicting labels.
- **URL length:** median 27.00, mean 34.57, range 13.00 to 6097.00.

Observed columns (in loaded order):
`URL`, `URLLength`, `Domain`, `DomainLength`, `IsDomainIP`, `TLD`, `URLSimilarityIndex`,
  `CharContinuationRate`, `TLDLegitimateProb`, `URLCharProb`, `TLDLength`,
  `NoOfSubDomain`, `HasObfuscation`, `NoOfObfuscatedChar`, `ObfuscationRatio`,
  `NoOfLettersInURL`, `LetterRatioInURL`, `NoOfDegitsInURL`, `DegitRatioInURL`,
  `NoOfEqualsInURL`, `NoOfQMarkInURL`, `NoOfAmpersandInURL`,
  `NoOfOtherSpecialCharsInURL`, `SpacialCharRatioInURL`, `IsHTTPS`, `LineOfCode`,
  `LargestLineLength`, `HasTitle`, `Title`, `DomainTitleMatchScore`,
  `URLTitleMatchScore`, `HasFavicon`, `Robots`, `IsResponsive`, `NoOfURLRedirect`,
  `NoOfSelfRedirect`, `HasDescription`, `NoOfPopup`, `NoOfiFrame`,
  `HasExternalFormSubmit`, `HasSocialNet`, `HasSubmitButton`, `HasHiddenFields`,
  `HasPasswordField`, `Bank`, `Pay`, `Crypto`, `HasCopyrightInfo`, `NoOfImage`,
  `NoOfCSS`, `NoOfJS`, `NoOfSelfRef`, `NoOfEmptyRef`, `NoOfExternalRef`, `label`

## Target column and label mapping

Target column: **`label`**. Dataset-documented mapping: `0` = **Phishing**, `1` = **Legitimate**. The
original numeric `label` values are preserved; visualizations use the derived
`target_label` column only.

| class | records | percent |
| --- | --- | --- |
| Legitimate | 134850 | 57.19 |
| Phishing | 100945 | 42.81 |

## Missing values

No missing values were observed in the loaded data.

## Duplicate summary

No rows were removed. Duplicate counts are evidence for follow-up review, not
an instruction to deduplicate. Conflicting target values are explicitly
reported above.

## Statistical observations

| feature | mean | median | min | max |
| --- | --- | --- | --- | --- |
| URLLength | 34.57 | 27.00 | 13.00 | 6097.00 |
| DomainLength | 21.47 | 20.00 | 4.00 | 110.00 |
| NoOfSubDomain | 1.16 | 1.00 | 0.00 | 10.00 |
| NoOfOtherSpecialCharsInURL | 2.34 | 1.00 | 0.00 | 499.00 |

### Binary feature comparison

Percentages below are the observed rate where the source feature equals `1`;
they are not interpreted as causality.

| feature | class | dataset value 1 (%) |
| --- | --- | --- |
| IsHTTPS | Legitimate | 100.0 |
| IsHTTPS | Phishing | 49.22 |
| IsDomainIP | Legitimate | 0.0 |
| IsDomainIP | Phishing | 0.63 |

## Visualization findings

Generated figure files:

- **Class Count:** `figures/01_class_count.png`
- **Class Distribution:** `figures/02_class_distribution.png`
- **Url Length:** `figures/03_url_length_distribution.png`
- **Domain Length:** `figures/04_domain_length_distribution.png`
- **Subdomain Count:** `figures/05_subdomain_distribution.png`
- **Special Characters:** `figures/06_special_character_distribution.png`
- **Https Comparison:** `figures/07_https_usage_by_class.png`
- **Ip Comparison:** `figures/08_ip_address_usage_by_class.png`
- **Correlation:** `figures/09_numerical_feature_correlation.png`
- **Characteristic Boxplots:** `figures/10_url_characteristic_boxplots.png`

Observed results from the generated plots:

- The class-count and class-distribution plots show
  134,850 legitimate
  (57.19%) and
  100,945 phishing
  (42.81%) records.
- URL length has mean 34.57 and median
  27.00; the mean being larger than the median and
  the observed maximum indicate a long upper tail. Review the histogram and
  boxplots before choosing any future transformations.
- Class-specific medians for selected boxplot/distribution features:

| feature | Legitimate | Phishing |
| --- | --- | --- |
| URLLength | 26.0 | 34.0 |
| DomainLength | 19.0 | 22.0 |
| NoOfSubDomain | 1.0 | 1.0 |
| NoOfOtherSpecialCharsInURL | 1.0 | 3.0 |

- The HTTPS and IP-address indicator plots compare the value-1 percentages
  shown in the binary feature table above.
- The numerical correlation heatmap's strongest observed pairwise
  correlations (excluding the diagonal and target) are:

| feature pair | correlation |
| --- | --- |
| DomainTitleMatchScore / URLTitleMatchScore | 0.961 |
| URLLength / NoOfLettersInURL | 0.956 |
| URLLength / NoOfDegitsInURL | 0.836 |
| NoOfDegitsInURL / NoOfEqualsInURL | 0.806 |
| HasObfuscation / ObfuscationRatio | 0.799 |

These are descriptive associations in this dataset, not causal relationships
or evidence that a feature is safe or available at prediction time. Interpret
them alongside the feature definitions and collection process.

## Potential data quality and leakage issues

- The UCI page reports no missing values; the summary above verifies the
  loaded copy rather than assuming that claim.
- Exact duplicate rows and repeated URLs should be investigated with their
  labels before any future split or deduplication.
- `FILENAME` is an identifier/other field and must not be used as a model
  input. `label` is the target, not a feature.
- The dataset mixes URL-derived variables with page-content variables.
  Content-dependent variables are unavailable from a URL string alone and
  require a separately designed, safe acquisition pipeline. Do not treat all
  listed features as available at prediction time.
- Similarity/probability/derived fields may depend on reference corpora or
  dataset construction; verify their calculation and temporal availability
  before considering them for future modeling.
- URL and domain strings may contain sensitive or live indicators. This phase
  does not open, resolve, or execute any supplied URL.

## Initial conclusions

This dataset contains both URL-only and webpage-dependent evidence. Its class
distribution and observed feature summaries are shown above; no model has
been trained and no model metrics are claimed. Before modeling, define an
inference-time feature set, inspect duplicate URL/label conflicts, and prevent
identifiers or post-analysis information from entering the inputs.
