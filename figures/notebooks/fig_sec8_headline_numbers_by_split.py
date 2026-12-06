"""
# Headline numbers by split protocol (affective, workload and mental-state EEG)

Data: `../data/fig_sec8_headline_numbers_by_split_data.csv`, one row per reported number from cluster_08 figure_data
`c08-headline-numbers-by-split-protocol` (evidence version e97e3589). Two rows of the original 234 were removed before export
under the quarantine rule (rows 208 and 210), leaving 232.

This is a restricted-scope rebuild from the supplied rows only. Rows are dropped when:
1. the value is a non-recoverable extraction artefact or a duplicate record;
2. the row carries an integrity flag (arm choice, sentence mismatch, range reduced to a bound, recorded n not the evaluation n, duplicate);
3. the plotted number cannot be found in its own source sentence;
4. the value is a range, an 'up to' value or an approximation;
5. the metric is not accuracy, balanced accuracy, F1 or AUROC (error, correlation, R², deltas, composite scores);
6. the task is not a cognitive, affective or mental-state task (e.g. TUAB, Siena, PhysioNet motor imagery, R-peak detection, RSVP speller);
7. the row is a same-paper leakage audit (Racz2026information, Aggul2026window), drawn instead as a leaky → leakage-free arrow.

No mean, median, box or regression is computed across split or evaluation protocols.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd())
import sys, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from shared_style import COLORS, SPLIT_COLORS, EVAL_MARKERS, apply_style_print, save_figure, add_panel_label
apply_style_print()

df = pd.read_csv('../data/fig_sec8_headline_numbers_by_split_data.csv')
print('rows loaded:', len(df))
print(df['split_protocol_class'].value_counts().to_dict())

def metric_family(label):
    m = str(label).lower()
    excl = ['mae', 'rmse', 'mape', 'r^2', 'r-squared', 'r2', 'correlation', 'isc', 'gain', 'drop',
            'change', 'difference', 'macro-average score', 'mean score', 'precision/f1 mean', 'adapacc']
    if any(e in m for e in excl):
        return None
    if m.startswith('acc') or m.startswith('test acc') or m.startswith('mean acc'):
        return 'accuracy'
    if 'auc' in m or 'auroc' in m:
        return 'AUROC'
    if 'balanced' in m or 'bacc' in m or re.search(r'\bbac\b', m):
        return 'balanced accuracy'
    if 'f1' in m and 'acc' not in m:
        return 'F1'
    if 'acc' in m:
        return 'accuracy'
    return None

def num_tokens(s):
    s = str(s).replace('\u2212', '-')
    out = set()
    for t in re.findall(r'\d+(?:\.\d+)?', s):
        t2 = t.lstrip('0') or '0'
        if '.' in t2:
            t2 = t2.rstrip('0').rstrip('.')
        if t2.startswith('.'):
            t2 = '0' + t2
        out.add(t2)
    return out

def traceable(row):
    v = row['value_numeric']
    if pd.isna(v):
        return False
    src = str(row['value_source_sentence'])
    toks = num_tokens(src)
    cands = set()
    for x in (v, v * 100, v / 100):
        for fmt in ('{:.0f}', '{:.1f}', '{:.2f}', '{:.3f}', '{:.4f}', '{:g}'):
            cands |= num_tokens(fmt.format(x))
    if toks & cands:
        return True
    m = re.search(r'\d+(?:\.\d+)?', str(row['value']))
    return bool(m and m.group(0) in src)

OFF_DOMAIN = ['TUAB', 'Siena', 'PhysioNet-MI', 'PhysioNet Motor Imagery', 'CHB-MIT', 'R-Peak', 'RSVP']
AUDIT_ARROWS = {'Racz2026information': 58.06, 'Aggul2026window': 60.98}   # leakage-free values in the same source sentences
AUDIT_LABELS = {'Racz2026information': 'Racz and Csukly\n2026 (RepOD,\nCNN)', 'Aggul2026window': 'Aggul 2026\n(ADHD,\nRandom Forest)'}

def exclusion_reason(row):
    st = row['audit_row_status']
    if st == 'excluded_from_plot':
        return 'non-recoverable value or duplicate record'
    if st == 'flag_only':
        return 'integrity flag: ' + str(row['audit_row_status_reason']).split(':')[0]
    if not traceable(row):
        return 'value not found in its source sentence'
    v = re.sub(r'\(.*?\)', '', str(row['value']).lower())
    if 'up to' in v or '~' in v or re.search(r'\d\s*[-\u2013]\s*0?\.?\d', v) and 'vs' not in v and '±' not in v:
        return 'range, up-to or approximate value'
    if metric_family(row['metric']) is None:
        return 'metric not accuracy, balanced accuracy, F1 or AUROC'
    if any(o.lower() in str(row['study_system']).lower() for o in OFF_DOMAIN):
        return 'task not cognitive, affective or mental-state'
    if row['cite_key'] in AUDIT_ARROWS:
        return 'drawn as same-paper leaky -> leakage-free arrow'
    return ''

df['exclusion_reason'] = df.apply(exclusion_reason, axis=1)
df['family'] = df['metric'].map(metric_family)
df['value_pct'] = np.where(df['value_numeric'] <= 1.0, df['value_numeric'] * 100, df['value_numeric'])

WORDS = {'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}
def n_classes(row):
    t = (str(row['taxonomic_level']) + ' ' + str(row['metric'])).lower()
    m = re.search(r'(\d+)-class', t)
    if m:
        return int(m.group(1))
    for w, k in WORDS.items():
        if w + '-class' in t or w + ' class' in t:
            return k
    if 'binary' in t:
        return 2
    nvs = len(re.findall(r'\bvs\.?\b', t))
    if nvs:
        return nvs + 1
    return np.nan

df['n_classes'] = df.apply(n_classes, axis=1)
df['class_group'] = np.where(df['n_classes'] == 2, 'binary', np.where(df['n_classes'] > 2, 'multi-class', 'not stated'))

plot_df = df[df['exclusion_reason'] == ''].copy()
excluded = df[df['exclusion_reason'] != ''][['row_index', 'cite_key', 'metric', 'value', 'split_protocol_class', 'exclusion_reason']]
print('rows before exclusions:', len(df), '| plotted:', len(plot_df), '| excluded:', len(excluded))
print(excluded['exclusion_reason'].value_counts().to_dict())
print(pd.crosstab(plot_df['family'], plot_df['split_protocol_class']))
excluded.to_csv('../data/fig_sec8_headline_numbers_by_split_excluded.csv', index=False)

FAMILIES = ['accuracy', 'balanced accuracy', 'F1', 'AUROC']
SPLITS = ['cross-subject', 'within-subject', 'pooled', 'unclear']
GROUPS = ['binary', 'multi-class', 'not stated']
rng = np.random.default_rng(0)

counts = plot_df.groupby('family').size()
fig = plt.figure(figsize=(7.2, 8.6))
gs = fig.add_gridspec(4, 5, height_ratios=[3.0, 1.4, 1.4, 1.4], width_ratios=[1, 1, 1, 1, 0.75],
                      hspace=0.45, wspace=0.12)
axes = {}
for i, fam in enumerate(FAMILIES):
    for j, sp in enumerate(SPLITS):
        ax = fig.add_subplot(gs[i, j])
        axes[(fam, sp)] = ax
        sub = plot_df[(plot_df['family'] == fam) & (plot_df['split_protocol_class'] == sp)]
        for g_i, grp in enumerate(GROUPS):
            gsub = sub[sub['class_group'] == grp]
            x = g_i + rng.uniform(-0.22, 0.22, len(gsub))
            for xi, (_, r) in zip(x, gsub.iterrows()):
                mk, filled = EVAL_MARKERS.get(r['evaluation_protocol_class'], ('o', False))
                col = SPLIT_COLORS[sp]
                ax.scatter(xi, r['value_pct'], s=16, marker=mk, linewidths=0.8,
                           facecolors=col if filled else 'none', edgecolors=col, zorder=3)
                if fam in ('accuracy', 'balanced accuracy') and grp == 'multi-class' and not np.isnan(r['n_classes']):
                    ax.plot([xi - 0.12, xi + 0.12], [100 / r['n_classes']] * 2, color=COLORS['chance_line'], lw=0.8, zorder=2)
        if fam in ('accuracy', 'balanced accuracy'):
            ax.plot([-0.4, 0.4], [50, 50], ls='--', color=COLORS['chance_line'], lw=0.8, zorder=1)
        if fam == 'AUROC':
            ax.axhline(50, ls='--', color=COLORS['chance_line'], lw=0.8, zorder=1)
        ax.set_ylim(0, 102)
        ax.set_xlim(-0.6, 2.6)
        ax.set_xticks(range(3))
        ax.set_xticklabels(['bin.', 'multi', 'n.s.'] if i == 3 else [])
        if j == 0:
            ax.set_ylabel(f'{fam} (%)')
        else:
            ax.set_yticklabels([])
        if i == 0:
            ax.set_title(sp, color=SPLIT_COLORS[sp], fontsize=9, fontweight='bold')
        ax.text(0.97, 0.03, f'n={len(sub)}', transform=ax.transAxes, ha='right', va='bottom', fontsize=7,
                color=COLORS['gray_700'])

# Same-paper leakage audits: leaky -> leakage-free arrows
audit_rows = df[df['cite_key'].isin(list(AUDIT_ARROWS))]
for i, fam in enumerate(FAMILIES):
    ax = fig.add_subplot(gs[i, 4])
    ax.set_ylim(0, 102); ax.set_xlim(-0.6, 0.6); ax.set_xticks([]); ax.set_yticklabels([])
    if i == 0:
        ax.set_title('same-paper\naudits', fontsize=9, fontweight='bold')
    for _, r in audit_rows.iterrows():
        if r['family'] != fam:
            continue
        hi, lo = r['value_pct'], AUDIT_ARROWS[r['cite_key']]
        ax.scatter(0, hi, s=18, marker='o', facecolors='none', edgecolors=SPLIT_COLORS['pooled'], zorder=3)
        ax.annotate('', xy=(0, lo), xytext=(0, hi),
                    arrowprops=dict(arrowstyle='->', color=COLORS['gray_700'], lw=1.0))
        ax.scatter(0, lo, s=18, marker='o', facecolors=SPLIT_COLORS['cross-subject'], edgecolors=SPLIT_COLORS['cross-subject'], zorder=3)
        ax.text(0.08, (hi + lo) / 2, AUDIT_LABELS[r['cite_key']], fontsize=6.5, va='center')
        ax.plot([-0.4, 0.4], [50, 50], ls='--', color=COLORS['chance_line'], lw=0.8, zorder=1)

from matplotlib.lines import Line2D
handles = [Line2D([], [], marker='o', ls='', mfc='none', mec='k', label='author-defined protocol'),
           Line2D([], [], marker='v', ls='', mfc='k', mec='k', label='named public dataset (not a standard evaluation protocol)'),
           Line2D([], [], ls='--', color=COLORS['chance_line'], label='chance, binary / AUROC'),
           Line2D([], [], ls='-', color=COLORS['chance_line'], label='chance, multi-class row')]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.005), fontsize=7.5)
fig.text(0.5, 0.035, 'class count (bin. = binary; multi = 3- to 10-class; n.s. = not stated)', ha='center', fontsize=8)
save_figure(fig, '../fig_sec8_headline_numbers_by_split.png')
print('saved ../fig_sec8_headline_numbers_by_split.png')
