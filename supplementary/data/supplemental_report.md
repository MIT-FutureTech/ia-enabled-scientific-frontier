# Supplementary Materials - Clean Data Report

## S1. Corpus Construction and Literature Search
- Final Dataset: N=268 papers; N=2507 comparisons

## S3. Method Taxonomy (Table S2)
- Cross-family AI replacement:
  - Traditional Statistics -> AI: 825
  - Scientific Computing -> AI: 297
- Other cross-family:
  - Scientific Computing -> Traditional Statistics: 149
- Within-family:
  - AI -> AI: 661
  - Traditional Statistics -> Traditional Statistics: 392
  - Scientific Computing -> Scientific Computing: 43
- Augmentation (hybrid):
  - SC -> SC+AI: 65
  - SC -> SC+TS: 29
  - SC+AI -> SC+AI: 21
  - SC+TS -> SC+AI: 14
  - SC+TS -> SC+TS: 11
- Total AI Replacement: 1122
- Total AI Augmentation: 79

## S4. Domain Consolidation (Table S3)
- Physical Modeling Sciences: 970
- Life Sciences: 520
- Earth & Space Sciences: 328
- Economic Sciences: 285
- Engineering: 166
- Other: 160
- Environmental & Agricultural Sciences: 78
- Total: 2507

## S5. Metric Harmonization
- Distinct Performance Metrics: 284
- Distinct Cost Metrics: 239
- Cost sign agreement: 1126/1135 (99.2%)
- Perf sign agreement: 2104/2170 (97.0%)

### Ties and Categorization (Rebased AI Replacement N=1122)
- Performance ties with cost reduction (WW): 36
- Performance ties with cost increases (LL): 16
- Joint ties (WW): 2

## S6. Data Completeness and Selective Reporting
### Completeness (Table S4)
- Binary Perf: 2507 (100%)
- Binary Cost: 2507 (100%)
- Quant Perf: 2170 (86.6%)
- Quant Cost: 1135 (45.3%)
- Both Quant: 995 (39.7%)

### Cost Reporting Rates by Domain Cluster (Table S5)
- Earth & Space Sciences: total=328, cost=108, rate=32.9%
- Economic Sciences: total=285, cost=36, rate=12.6%
- Engineering: total=166, cost=86, rate=51.8%
- Environmental & Agricultural Sciences: total=78, cost=27, rate=34.6%
- Life Sciences: total=520, cost=271, rate=52.1%
- Other: total=160, cost=139, rate=86.9%
- Physical Modeling Sciences: total=970, cost=468, rate=48.2%

### Selective Cost Reporting Test
- Chi-squared: chi2 = 0.055, df = 1, p = 0.814

## S7. Replacement-Sample Statistical Analyses
### Baseline Outcome Proportions (N=1122) (Table S6)
- WW: 237 (21.1%) [95% CI: 18.8%, 23.6%]
- PP: 512 (45.6%) [95% CI: 42.7%, 48.6%]
- EP: 156 (13.9%) [95% CI: 12.0%, 16.1%]
- LL: 217 (19.3%) [95% CI: 17.1%, 21.8%]

### AI Augmentation Proportions (N=79) (Table S7)
- WW: 55 (69.6%) [95% CI: 58.8%, 78.7%]
- PP: 15 (19.0%) [95% CI: 11.9%, 29.0%]
- EP: 6 (7.6%) [95% CI: 3.5%, 15.6%]
- LL: 3 (3.8%) [95% CI: 1.3%, 10.6%]

### Outcome Structure by Baseline Type (Table S8)
- Baseline TS (N=825):
  - WW: 13.9% [11.7%, 16.5%]
  - PP: 59.6% [56.3%, 62.9%]
  - EP: 2.8% [1.9%, 4.1%]
  - LL: 23.6% [20.9%, 26.7%]
- Baseline SC (N=297):
  - WW: 41.1% [35.6%, 46.8%]
  - PP: 6.7% [4.4%, 10.2%]
  - EP: 44.8% [39.2%, 50.5%]
  - LL: 7.4% [4.9%, 11.0%]

### Cost and Performance Effect Sizes by Baseline (Table S9)
- Baseline SC:
  - perf: n=176, Mean=+0.102 (+26.4%)
  - cost: n=137, Mean=-2.788, Median=-2.518
- Baseline TS:
  - perf: n=794, Mean=+0.090 (+23.2%)
  - cost: n=298, Mean=0.996, Median=1.000

### Outcome Variation Across Scientific Domains (Table S10)
- Chi-squared: chi2 = 244.96, df = 18, p = 8.634e-42
- Cramer's V = 0.270
| paper_domain | EP | LL | PP | WW |
|:---|---:|---:|---:|---:|
| Earth & Space Sciences | 42 | 17 | 60 | 74 |
| Economic Sciences | 1 | 29 | 71 | 33 |
| Engineering | 5 | 23 | 22 | 9 |
| Environmental & Agricultural Sciences | 1 | 2 | 21 | 9 |
| Life Sciences | 10 | 59 | 162 | 20 |
| Other | 2 | 7 | 62 | 12 |
| Physical Modeling Sciences | 95 | 80 | 114 | 80 |


## S8. Sensitivity and Robustness Analyses
### Leave-one-cluster-out Reliability (Table S11)
- Dropped Earth & Space Sciences (N=929): WW 17.5%, PP 48.7%, EP 12.3%, LL 21.5%
- Dropped Economic Sciences (N=988): WW 20.6%, PP 44.6%, EP 15.7%, LL 19.0%
- Dropped Engineering (N=1063): WW 21.4%, PP 46.1%, EP 14.2%, LL 18.3%
- Dropped Environmental & Agricultural Sciences (N=1089): WW 20.9%, PP 45.1%, EP 14.2%, LL 19.7%
- Dropped Life Sciences (N=871): WW 24.9%, PP 40.2%, EP 16.8%, LL 18.1%
- Dropped Other (N=1039): WW 21.7%, PP 43.3%, EP 14.8%, LL 20.2%
- Dropped Physical Modeling Sciences (N=753): WW 20.8%, PP 52.9%, EP 8.1%, LL 18.2%

### Quantitative Cost Only Checks (Table S12)
- Quant Cost Only (N=435): WW 24.4%, PP 44.1%, EP 20.7%, LL 10.8%
