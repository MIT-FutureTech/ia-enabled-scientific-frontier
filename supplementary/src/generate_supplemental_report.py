"""
Supplemental Material Analysis and Report Generation
AI Efficacy in Science Study

This script consolidates all statistical analyses, metric normalization, 
and robustness checks for the supplementary materials.

Outputs:
- supplemental_report.md: Main statistical tables and inferential results.
- metrics_analysis.md: Detailed breakdown of performance and cost metrics.
- metric_mappings.md: Examples of metric normalization.
- figs/funnel_plot.png: Visualization of publication bias.
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.stats.proportion as proportion
from scipy.stats import chi2_contingency, wilcoxon, trim_mean
import os
from pathlib import Path

# Paths based on script location
SCRIPT_DIR = Path(__file__).resolve().parent
SUPP_DIR = SCRIPT_DIR.parent
PAPER_DIR = SUPP_DIR.parent

db_path = PAPER_DIR / 'data' / 'processed_db.csv'
df = pd.read_csv(db_path)
df_orig = df.copy()

# Setup is_lower_better correctly
is_lower_better = ((df['perf_binary'] != 0) & (np.sign(df['relative_perf']) != df['perf_binary']) & df['relative_perf'].notna())
df.loc[is_lower_better, 'relative_perf'] = -df.loc[is_lower_better, 'relative_perf']

df['is_aug'] = df['comparison_type'].isin(['SC/SC+AI', 'SC+TS/SC+AI'])

# Normalize comparison_type
df_norm = df.copy()
for idx, row in df_norm.iterrows():
    ct = str(row['comparison_type'])
    if ct in ['AI/TS', 'TS/AI']:
        df_norm.at[idx, 'comparison_type'] = 'TS/AI'
        if ct == 'AI/TS':
            for col in ['perf_binary', 'cost_binary', 'relative_perf', 'relative_cost']:
                if pd.notna(row[col]): df_norm.at[idx, col] = -row[col]
    elif ct in ['AI/SC', 'SC/AI']:
        df_norm.at[idx, 'comparison_type'] = 'SC/AI'
        if ct == 'AI/SC':
            for col in ['perf_binary', 'cost_binary', 'relative_perf', 'relative_cost']:
                if pd.notna(row[col]): df_norm.at[idx, col] = -row[col]

repl_ai = df_norm[df_norm['comparison_type'].isin(['TS/AI', 'SC/AI']) & ~df_norm['is_aug']].copy()
aug_ai = df_norm[df_norm['is_aug']].copy()

def get_quadrant(p, c):
    if pd.isna(p) or pd.isna(c): return np.nan
    if (p == 1 and c in [-1, 0]) or (p == 0 and c == -1) or (p == 0 and c == 0): return 'WW'
    if p == 1 and c == 1: return 'PP'
    if p == -1 and c in [-1, 0]: return 'EP'
    if (p == -1 and c == 1) or (p == 0 and c == 1): return 'LL'
    return np.nan

repl_ai['quadrant'] = repl_ai.apply(lambda r: get_quadrant(r['perf_binary'], r['cost_binary']), axis=1)
aug_ai['quadrant'] = aug_ai.apply(lambda r: get_quadrant(r['perf_binary'], r['cost_binary']), axis=1)

report_path = SUPP_DIR / 'data' / 'supplemental_report.md'
report_path.parent.mkdir(parents=True, exist_ok=True)

with open(report_path, 'w') as f:
    f.write("# Supplementary Materials - Clean Data Report\n\n")

    # S1
    f.write("## S1. Corpus Construction and Literature Search\n")
    f.write(f"- Final Dataset: N={df['paper_id'].nunique()} papers; N={len(df)} comparisons\n\n")

    # S3
    f.write("## S3. Method Taxonomy (Table S2)\n")
    dist = df_norm['comparison_type'].value_counts()
    f.write("- Cross-family AI replacement:\n")
    f.write(f"  - Traditional Statistics -> AI: {dist.get('TS/AI', 0)}\n")
    f.write(f"  - Scientific Computing -> AI: {dist.get('SC/AI', 0)}\n")
    f.write("- Other cross-family:\n")
    f.write(f"  - Scientific Computing -> Traditional Statistics: {dist.get('SC/TS', 0)}\n")
    f.write("- Within-family:\n")
    f.write(f"  - AI -> AI: {dist.get('AI/AI', 0)}\n")
    f.write(f"  - Traditional Statistics -> Traditional Statistics: {dist.get('TS/TS', 0)}\n")
    f.write(f"  - Scientific Computing -> Scientific Computing: {dist.get('SC/SC', 0)}\n")
    f.write("- Augmentation (hybrid):\n")
    for ct in ['SC/SC+AI', 'SC/SC+TS', 'SC+AI/SC+AI', 'SC+TS/SC+AI', 'SC+TS/SC+TS']:
        f.write(f"  - {ct.replace('/', ' -> ')}: {dist.get(ct, 0)}\n")
    f.write(f"- Total AI Replacement: {len(repl_ai)}\n")
    f.write(f"- Total AI Augmentation: {len(aug_ai)}\n\n")

    # S4
    f.write("## S4. Domain Consolidation (Table S3)\n")
    dom_counts = df['paper_domain'].value_counts()
    for dom, count in dom_counts.items():
        f.write(f"- {dom}: {count}\n")
    f.write(f"- Total: {len(df)}\n\n")

    # S5
    import re
    def normalize_metric(text):
        if pd.isna(text): return None
        text = str(text).lower()
        text = re.sub(r'\(.*?\)', '', text) # remove units in parentheses
        text = re.sub(r'[^a-z0-9\s/]', ' ', text) # remove special chars
        text = re.sub(r'\s+', ' ', text).strip()
        aliases = {
            'rmse': ['root mean square error', 'root mean squared error'],
            'mse': ['mean square error', 'mean squared error'],
            'mae': ['mean absolute error'],
            'mape': ['mean absolute percentage error'],
            'r2': ['r 2', 'r squared', 'r2 score', 'coefficient of determination'],
            'acc': ['accuracy', 'acc'],
            'f1': ['f1 score', 'f1 measure'],
            'auc': ['auc roc', 'roc auc', 'area under curve'],
            'loss': ['training loss', 'validation loss', 'test loss'],
            'time': ['computational time', 'execution time', 'running time', 'run time', 'computation time', 'wall clock time', 'elapsed time'],
            'speedup': ['computational speedup', 'speed up'],
            'inference time': ['prediction time', 'testing time'],
            'training time': ['train time'],
            'flops': ['floating point operations', 'gflops', 'tflops', 'computational complexity'],
            'memory': ['memory usage', 'memory consumption', 'ram usage', 'ram']
        }
        for std, vars_list in aliases.items():
            if text in vars_list or text == std: 
                return std.upper() if std in ['rmse', 'mse', 'mae', 'mape', 'r2', 'auc', 'f1', 'flops'] else std.title()
        return text.title()

    df['norm_perf'] = df['perf_metric'].apply(normalize_metric)
    df['norm_cost'] = df['cost_metric'].apply(normalize_metric)

    orig_perf_distinct = df['perf_metric'].nunique()
    orig_cost_distinct = df['cost_metric'].nunique()
    norm_perf_distinct = df['norm_perf'].nunique()
    norm_cost_distinct = df['norm_cost'].nunique()
    
    perf_counts = df['norm_perf'].value_counts()
    cost_counts = df['norm_cost'].value_counts()

    metrics_out = SUPP_DIR / 'data' / 'metrics_analysis.md'
    with open(metrics_out, 'w') as fm:
        fm.write("# Metrics Normalization and Analysis\n\n")
        fm.write("## Overview\n")
        fm.write(f"- **Original Distinct Performance Metrics**: {orig_perf_distinct}\n")
        fm.write(f"- **Normalized Distinct Performance Metrics**: {norm_perf_distinct}\n")
        fm.write(f"- **Reduction in Perf Metrics**: {orig_perf_distinct - norm_perf_distinct} ({(1 - norm_perf_distinct/orig_perf_distinct)*100:.1f}%) \n\n")
        fm.write(f"- **Original Distinct Cost Metrics**: {orig_cost_distinct}\n")
        fm.write(f"- **Normalized Distinct Cost Metrics**: {norm_cost_distinct}\n")
        fm.write(f"- **Reduction in Cost Metrics**: {orig_cost_distinct - norm_cost_distinct} ({(1 - norm_cost_distinct/orig_cost_distinct)*100:.1f}%) \n\n")

        fm.write("## Top 25 Normalized Performance Metrics\n")
        fm.write("| Rank | Metric | Count | Percentage |\n")
        fm.write("|------|--------|-------|------------|\n")
        total_perf = df['norm_perf'].notna().sum()
        for i, (metric, count) in enumerate(perf_counts.head(25).items(), 1):
            fm.write(f"| {i} | {metric} | {count} | {count/total_perf*100:.1f}% |\n")
        fm.write("\n")
        
        fm.write("## Top 25 Normalized Cost Metrics\n")
        fm.write("| Rank | Metric | Count | Percentage |\n")
        fm.write("|------|--------|-------|------------|\n")
        total_cost = df['norm_cost'].notna().sum()
        for i, (metric, count) in enumerate(cost_counts.head(25).items(), 1):
            fm.write(f"| {i} | {metric} | {count} | {count/total_cost*100:.1f}% |\n")
        fm.write("\n")

        fm.write("## Long-Tail Distribution\n")
        fm.write("- **Performance Metrics appearing only once**: " + str((perf_counts == 1).sum()) + "\n")
        fm.write("- **Cost Metrics appearing only once**: " + str((cost_counts == 1).sum()) + "\n")

    mapping_path = SUPP_DIR / 'data' / 'metric_mappings.md'
    with open(mapping_path, 'w') as mm:
        mm.write("# Selected Metric Normalization Mappings\n\n")
        mm.write("## Performance Metrics (Original -> Normalized)\n")
        perf_mapping = df.dropna(subset=['perf_metric'])[['perf_metric', 'norm_perf']].drop_duplicates().sort_values('perf_metric')
        for _, row in perf_mapping.sample(min(20, len(perf_mapping))).iterrows():
             mm.write(f"- `{row['perf_metric']}` -> `{row['norm_perf']}`\n")
        mm.write("\n## Cost Metrics (Original -> Normalized)\n")
        cost_mapping = df.dropna(subset=['cost_metric'])[['cost_metric', 'norm_cost']].drop_duplicates().sort_values('cost_metric')
        for _, row in cost_mapping.sample(min(20, len(cost_mapping))).iterrows():
             mm.write(f"- `{row['cost_metric']}` -> `{row['norm_cost']}`\n")

    f.write("## S5. Metric Harmonization\n")
    unique_perf = df['perf_metric'].apply(normalize_metric).nunique()
    unique_cost = df['cost_metric'].apply(normalize_metric).nunique()
    f.write(f"- Distinct Performance Metrics: {unique_perf}\n")
    f.write(f"- Distinct Cost Metrics: {unique_cost}\n")
    
    cost_matches = df_orig.apply(lambda r: 1 if not pd.isna(r['relative_cost']) and not pd.isna(r['cost_binary']) and ((r['relative_cost']>0 and r['cost_binary']==1) or (r['relative_cost']<0 and r['cost_binary']==-1) or (r['relative_cost']==0 and r['cost_binary']==0)) else (0 if not pd.isna(r['relative_cost']) and not pd.isna(r['cost_binary']) else np.nan), axis=1)
    perf_matches = df_orig.apply(lambda r: 1 if not pd.isna(r['relative_perf']) and not pd.isna(r['perf_binary']) and ((r['relative_perf']>0 and r['perf_binary']==1) or (r['relative_perf']<0 and r['perf_binary']==-1) or (r['relative_perf']==0 and r['perf_binary']==0)) else (0 if not pd.isna(r['relative_perf']) and not pd.isna(r['perf_binary']) else np.nan), axis=1)
    f.write(f"- Cost sign agreement: {cost_matches.sum():.0f}/{cost_matches.notna().sum()} ({(cost_matches.sum()/cost_matches.notna().sum()*100):.1f}%)\n")
    f.write(f"- Perf sign agreement: {perf_matches.sum():.0f}/{perf_matches.notna().sum()} ({(perf_matches.sum()/perf_matches.notna().sum()*100):.1f}%)\n\n")

    f.write("### Ties and Categorization (Rebased AI Replacement N=1122)\n")
    perf_tie_cost_red = ((repl_ai['perf_binary'] == 0) & (repl_ai['cost_binary'] == -1)).sum()
    perf_tie_cost_inc = ((repl_ai['perf_binary'] == 0) & (repl_ai['cost_binary'] == 1)).sum()
    joint_ties = ((repl_ai['perf_binary'] == 0) & (repl_ai['cost_binary'] == 0)).sum()
    f.write(f"- Performance ties with cost reduction (WW): {perf_tie_cost_red}\n")
    f.write(f"- Performance ties with cost increases (LL): {perf_tie_cost_inc}\n")
    f.write(f"- Joint ties (WW): {joint_ties}\n\n")

    # S6
    f.write("## S6. Data Completeness and Selective Reporting\n")
    perf_quant = df['relative_perf'].notna()
    cost_quant = df['relative_cost'].notna()
    f.write(f"### Completeness (Table S4)\n")
    f.write(f"- Binary Perf: {df['perf_binary'].notna().sum()} (100%)\n")
    f.write(f"- Binary Cost: {df['cost_binary'].notna().sum()} (100%)\n")
    f.write(f"- Quant Perf: {perf_quant.sum()} ({(perf_quant.sum()/len(df)*100):.1f}%)\n")
    f.write(f"- Quant Cost: {cost_quant.sum()} ({(cost_quant.sum()/len(df)*100):.1f}%)\n")
    f.write(f"- Both Quant: {(perf_quant & cost_quant).sum()} ({((perf_quant & cost_quant).sum()/len(df)*100):.1f}%)\n\n")

    f.write("### Cost Reporting Rates by Domain Cluster (Table S5)\n")
    counts_c = df.groupby('paper_domain')['relative_cost'].count()
    totals_c = df.groupby('paper_domain').size()
    for dom in totals_c.index:
        f.write(f"- {dom}: total={totals_c[dom]}, cost={counts_c[dom]}, rate={counts_c[dom]/totals_c[dom]*100:.1f}%\n")
    
    f.write("\n### Selective Cost Reporting Test\n")
    ai_repl_s6 = repl_ai.copy()
    ai_repl_s6['quant_cost_avail'] = ai_repl_s6['relative_cost'].notna()
    ai_repl_s6['perf_outcome_binary'] = ai_repl_s6['perf_binary'] == 1
    chi2, p, dof, ex = chi2_contingency(pd.crosstab(ai_repl_s6['perf_outcome_binary'], ai_repl_s6['quant_cost_avail']), correction=True)
    f.write(f"- Chi-squared: chi2 = {chi2:.3f}, df = {dof}, p = {p:.3f}\n\n")

    # S7
    f.write("## S7. Replacement-Sample Statistical Analyses\n")
    f.write(f"### Baseline Outcome Proportions (N={len(repl_ai)}) (Table S6)\n")
    for q in ['WW', 'PP', 'EP', 'LL']:
        count = (repl_ai['quadrant'] == q).sum()
        pct = count / len(repl_ai)
        ci = proportion.proportion_confint(count, len(repl_ai), method='wilson')
        f.write(f"- {q}: {count} ({pct*100:.1f}%) [95% CI: {ci[0]*100:.1f}%, {ci[1]*100:.1f}%]\n")

    f.write(f"\n### AI Augmentation Proportions (N={len(aug_ai)}) (Table S7)\n")
    for q in ['WW', 'PP', 'EP', 'LL']:
        count = (aug_ai['quadrant'] == q).sum()
        pct = count / len(aug_ai) if len(aug_ai) > 0 else 0
        ci = proportion.proportion_confint(count, len(aug_ai), method='wilson') if len(aug_ai) > 0 else (0,0)
        f.write(f"- {q}: {count} ({pct*100:.1f}%) [95% CI: {ci[0]*100:.1f}%, {ci[1]*100:.1f}%]\n")

    f.write("\n### Outcome Structure by Baseline Type (Table S8)\n")
    for b_type in ['TS/AI', 'SC/AI']:
        b_df = repl_ai[repl_ai['comparison_type'] == b_type]
        f.write(f"- Baseline {b_type.split('/')[0]} (N={len(b_df)}):\n")
        for q in ['WW', 'PP', 'EP', 'LL']:
            count = (b_df['quadrant'] == q).sum()
            ci = proportion.proportion_confint(count, len(b_df), method='wilson')
            f.write(f"  - {q}: {(count/len(b_df)*100):.1f}% [{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]\n")
            
    f.write("\n### Cost and Performance Effect Sizes by Baseline (Table S9)\n")
    for b_type in ['SC/AI', 'TS/AI']:
        b_df = repl_ai[repl_ai['comparison_type'] == b_type]
        p_vals = pd.to_numeric(b_df['relative_perf'], errors='coerce').dropna()
        c_vals = pd.to_numeric(b_df['relative_cost'], errors='coerce').dropna()
        f.write(f"- Baseline {b_type.split('/')[0]}:\n")
        f.write(f"  - perf: n={len(p_vals)}, Mean=+{p_vals.mean():.3f} (+{(10**p_vals.mean() - 1)*100:.1f}%)\n")
        f.write(f"  - cost: n={len(c_vals)}, Mean={c_vals.mean():.3f}, Median={c_vals.median():.3f}\n")

    f.write("\n### Outcome Variation Across Scientific Domains (Table S10)\n")
    cont = pd.crosstab(repl_ai['paper_domain'], repl_ai['quadrant'])
    c, p_val_cont, dof_cont, ex = chi2_contingency(cont)
    v = np.sqrt((c/cont.sum().sum()) / (min(cont.shape)-1))
    f.write(f"- Chi-squared: chi2 = {c:.2f}, df = {dof_cont}, p = {p_val_cont:.3e}\n")
    f.write(f"- Cramer's V = {v:.3f}\n")
    f.write(f"| paper_domain | EP | LL | PP | WW |\n")
    f.write(f"|:---|---:|---:|---:|---:|\n")
    for domain, row in cont.iterrows():
        f.write(f"| {domain} | {row['EP']} | {row['LL']} | {row['PP']} | {row['WW']} |\n")
    f.write("\n")


    # S8
    f.write("\n## S8. Sensitivity and Robustness Analyses\n")
    f.write("### Leave-one-cluster-out Reliability (Table S11)\n")
    for cl in sorted(repl_ai['paper_domain'].unique()):
        subset = repl_ai[repl_ai['paper_domain'] != cl]
        cnts = subset['quadrant'].value_counts()
        n = len(subset)
        f.write(f"- Dropped {cl} (N={n}): WW {cnts.get('WW',0)/n*100:.1f}%, PP {cnts.get('PP',0)/n*100:.1f}%, EP {cnts.get('EP',0)/n*100:.1f}%, LL {cnts.get('LL',0)/n*100:.1f}%\n")

    f.write("\n### Quantitative Cost Only Checks (Table S12)\n")
    qc_only = repl_ai[repl_ai['relative_cost'].notna()]
    cnts_qc = qc_only['quadrant'].value_counts()
    n_qc = len(qc_only)
    f.write(f"- Quant Cost Only (N={n_qc}): WW {cnts_qc.get('WW',0)/n_qc*100:.1f}%, PP {cnts_qc.get('PP',0)/n_qc*100:.1f}%, EP {cnts_qc.get('EP',0)/n_qc*100:.1f}%, LL {cnts_qc.get('LL',0)/n_qc*100:.1f}%\n")

