"""
shared_style.py — Publication-quality figure defaults for Computational Reviews.

Usage:
    from shared_style import apply_style, COLORS, PALETTES, save_figure
    apply_style()  # Call once at start
    
    fig, ax = plt.subplots(figsize=FIGSIZE['full'])
    # ... your plot code ...
    save_figure(fig, 'fig_name.png')
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np


# ═══════════════════════════════════════════════════════════
# COLOR PALETTES
# ═══════════════════════════════════════════════════════════

COLORS = {
    # Primary palette — high-contrast, colorblind-friendly
    'blue':        '#2563EB',  # vivid blue
    'green':       '#059669',  # emerald
    'red':         '#DC2626',  # clear red
    'amber':       '#D97706',  # warm amber
    'purple':      '#7C3AED',  # violet
    'teal':        '#0891B2',  # cyan-teal
    'pink':        '#DB2777',  # magenta-pink
    'indigo':      '#4F46E5',  # deep indigo
    
    # Neutral tones
    'gray_900':    '#111827',  # near-black text
    'gray_700':    '#374151',  # secondary text
    'gray_500':    '#6B7280',  # tertiary text
    'gray_300':    '#D1D5DB',  # borders, gridlines
    'gray_100':    '#F3F4F6',  # subtle backgrounds
    'white':       '#FFFFFF',
    
    # Semantic colors
    'positive':    '#059669',  # confirmed, replicated
    'negative':    '#DC2626',  # contested, failed
    'neutral':     '#6B7280',  # unknown, pending
    'highlight':   '#2563EB',  # emphasis
    
    # Agent colors (for pipeline figures)
    'coordinator': '#475569',  # slate
    'expert':      '#059669',  # emerald
    'dataml':      '#2563EB',  # blue
    'barrier':     '#DC2626',  # red
    'gate':        '#D97706',  # amber
}

# Ordered palettes for categorical data
PALETTES = {
    'categorical_6': ['#2563EB', '#059669', '#DC2626', '#D97706', '#7C3AED', '#0891B2'],
    'categorical_8': ['#2563EB', '#059669', '#DC2626', '#D97706', '#7C3AED', '#0891B2', '#DB2777', '#4F46E5'],
    'sequential_blue': ['#DBEAFE', '#93C5FD', '#60A5FA', '#3B82F6', '#2563EB', '#1D4ED8', '#1E40AF'],
    'sequential_green': ['#D1FAE5', '#6EE7B7', '#34D399', '#10B981', '#059669', '#047857', '#065F46'],
    'diverging': ['#DC2626', '#F87171', '#FCA5A5', '#F3F4F6', '#93C5FD', '#3B82F6', '#2563EB'],
    'evidence_quality': ['#059669', '#D97706', '#6B7280'],  # replicated, single study, unknown
}


# ═══════════════════════════════════════════════════════════
# FIGURE SIZES (inches)
# ═══════════════════════════════════════════════════════════

FIGSIZE = {
    'full':      (14, 8),    # Full width, landscape
    'wide':      (14, 6),    # Full width, shorter
    'half':      (7, 5.5),   # Half width
    'square':    (8, 8),     # Square
    'tall':      (10, 12),   # Portrait
}


# ═══════════════════════════════════════════════════════════
# STYLE APPLICATION
# ═══════════════════════════════════════════════════════════

def apply_style():
    """Apply publication-quality matplotlib defaults. Call once at start."""
    
    plt.rcParams.update({
        # ─── Typography ───
        'font.family':         'sans-serif',
        'font.sans-serif':     ['Helvetica', 'Arial', 'DejaVu Sans'],
        'font.size':           13,         # Base font — readable at full width
        'axes.labelsize':      14,         # Axis labels
        'axes.titlesize':      16,         # Subplot titles
        'xtick.labelsize':     12,         # Tick labels
        'ytick.labelsize':     12,
        'legend.fontsize':     12,
        'legend.title_fontsize': 13,
        'figure.titlesize':    18,         # Suptitle
        
        # ─── Axis styling ───
        'axes.spines.top':     False,      # Remove top spine
        'axes.spines.right':   False,      # Remove right spine
        'axes.linewidth':      0.8,        # Thin axis lines
        'axes.edgecolor':      '#374151',  # Dark gray axis
        'axes.labelcolor':     '#111827',  # Near-black labels
        'axes.labelpad':       8,          # Space between label and axis
        
        # ─── Grid ───
        'axes.grid':           False,      # Grid off by default (add intentionally)
        'grid.color':          '#E5E7EB',
        'grid.linewidth':      0.5,
        'grid.linestyle':      '--',
        
        # ─── Ticks ───
        'xtick.major.size':    5,
        'ytick.major.size':    5,
        'xtick.major.width':   0.8,
        'ytick.major.width':   0.8,
        'xtick.color':         '#374151',
        'ytick.color':         '#374151',
        'xtick.direction':     'out',
        'ytick.direction':     'out',
        'xtick.major.pad':     5,
        'ytick.major.pad':     5,
        
        # ─── Legend ───
        'legend.frameon':      True,
        'legend.framealpha':   0.95,
        'legend.edgecolor':    '#D1D5DB',
        'legend.fancybox':     True,
        'legend.borderpad':    0.6,
        'legend.labelspacing': 0.5,
        
        # ─── Figure ───
        'figure.facecolor':    'white',
        'axes.facecolor':      'white',
        'savefig.facecolor':   'white',
        'savefig.dpi':         300,
        'savefig.bbox':        'tight',
        'savefig.pad_inches':  0.3,
        
        # ─── Lines and patches ───
        'lines.linewidth':     1.5,
        'patch.linewidth':     0.8,
    })


def save_figure(fig, filename, dpi=300):
    """Save figure with consistent settings."""
    fig.savefig(filename, dpi=dpi, bbox_inches='tight', 
                facecolor='white', pad_inches=0.3)
    plt.close(fig)


# ═══════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════

def add_panel_label(ax, label, x=-0.08, y=1.05, fontsize=18):
    """Add a panel label (a, b, c) to a subplot."""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=fontsize,
            fontweight='bold', va='top', ha='right', color=COLORS['gray_900'])


def lighten_color(hex_color, factor=0.3):
    """Return a lighter version of a hex color for backgrounds."""
    r, g, b = int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16)
    r = int(r + (255 - r) * factor)
    g = int(g + (255 - g) * factor)
    b = int(b + (255 - b) * factor)
    return f'#{r:02x}{g:02x}{b:02x}'


def add_source_note(ax, text, y=-0.12):
    """Add a small source/caveat note below the plot."""
    ax.text(0.5, y, text, transform=ax.transAxes, fontsize=10,
            color=COLORS['gray_500'], ha='center', va='top', fontstyle='italic')


# ---------------------------------------------------------------------------
# Merged section extensions (document assembly).
# Union of the symbols defined by the per-section copies of this module.
# Where two copies gave different values for the same key, the value used by
# the majority of notebooks referencing it was kept; see the merge log.
# ---------------------------------------------------------------------------

CHECKLIST_COLORS = {'reported': '#009E73', 'not_reported': '#BBBBBB', 'contradicted': '#CC79A7'}

CHECKLIST_HATCH = {'reported': '', 'not_reported': '//', 'contradicted': 'xx'}

COLORS.update({'split_within_subject': '#E69F00',
 'split_pooled': '#D55E00',
 'split_cross_subject': '#0072B2',
 'split_multiple': '#009E73',
 'split_unclear': '#999999',
 'split_na': '#CCCCCC',
 'era_baseline': '#4D4D4D',
 'era_forward': '#56B4E9',
 'venue_domain_journal': '#332288',
 'venue_ml_conference': '#117733',
 'venue_preprint': '#88CCEE',
 'venue_other': '#AAAAAA',
 'venue_unknown': '#DDDDDD',
 'rating_reported': '#009E73',
 'rating_not_reported': '#BBBBBB',
 'rating_contradicted': '#CC79A7',
 'table_header': '#E5E7EB',
 'table_highlight': '#FFF4DB',
 'split_within': '#E69F00',
 'split_cross': '#0072B2',
 'era_current': '#56B4E9',
 'resource_benchmark': '#332288',
 'resource_corpus': '#882255',
 'resource_archive': '#44AA99',
 'resource_challenge': '#DDCC77',
 'split_multiple_paired': '#009E73',
 'era_baseline_2010_2018': '#4D4D4D',
 'era_corpus_2019_2026': '#56B4E9',
 'checklist_reported': '#009E73',
 'checklist_not_reported': '#BBBBBB',
 'checklist_contradicted': '#CC79A7',
 'category_fill_1': '#E5E5E5',
 'category_fill_2': '#C8C8C8',
 'category_fill_3': '#A8A8A8',
 'category_fill_4': '#F4F4F4',
 'chance_line': '#6B7280',
 'flag_marker': '#CC79A7',
 'verdict_reported': '#009E73',
 'verdict_not_reported': '#BBBBBB',
 'verdict_contradicted': '#CC79A7',
 'era_corpus': '#56B4E9',
 'domain_clinical': '#882255',
 'domain_bci': '#44AA99',
 'domain_monitoring': '#DDCC77',
 'domain_other': '#888888',
 'text_box_fill': '#F4F4F4',
 'unverified': '#7F7F7F',
 'connector': '#9CA3AF',
 'split_paired': '#009E73',
 'split_cross_dataset': '#AA4499',
 'slope_gray': '#9CA3AF',
 'dir_pretraining': '#56B4E9',
 'dir_none': '#DDDDDD',
 'dir_baseline': '#E69F00',
 'dir_fm_vs_fm': '#CC79A7',
 'ladder_addressed': '#9FD8C3',
 'ladder_partly': '#F6EE9A',
 'ladder_not': '#D4D4D4',
 'ladder_separate': '#FFFFFF',
 'panel_eeg': '#DCEBF7',
 'panel_resource': '#FBE9CC',
 'panel_non_eeg': '#EAEAEA',
 'table_edge': '#9CA3AF'})

DIRECTION_COLORS = {'gain': '#0072B2',
 'drop': '#D55E00',
 'no change': '#7F7F7F',
 'favours pretraining': '#56B4E9',
 'no clear difference': '#DDDDDD',
 'favours baseline': '#E69F00',
 'favours new FM over FM baselines': '#CC79A7'}

DOMAIN_COLORS = {'Clinical': '#882255',
 'BCI': '#44AA99',
 'Monitoring (cognitive/affective)': '#DDCC77',
 'Other': '#888888'}

DOUBLE_COLUMN_IN = 7.204724409448819

ERA_COLORS = {'2010-2018': '#4D4D4D',
 '2019-2026': '#56B4E9',
 '2010-2018 baseline (dl-eeg-review coding)': '#4D4D4D',
 '2019-2026 evidence corpus': '#56B4E9',
 'baseline_2010_2018': '#4D4D4D',
 'corpus_2019_2026': '#56B4E9'}

EVAL_FILLED = {'MOABB': True,
 'Open EEG Bench': True,
 'NeuroAtlas': True,
 'EEG/EMG Foundation Challenge 2026': True,
 'EEG Foundation Challenge 2025': True,
 'BEETL 2021': True,
 'other named benchmark': True,
 'author-defined/none': False}

EVAL_MARKERS = {'MOABB': ('o', True),
 'Open EEG Bench': ('s', True),
 'NeuroAtlas': ('D', True),
 'EEG/EMG Foundation Challenge 2026': ('^', True),
 'EEG Foundation Challenge 2025': ('^', False),
 'BEETL 2021': ('^', True),
 'other named benchmark': ('v', True),
 'author-defined/none': ('o', False)}

EVIDENCE_CLASS_COLORS = {'visual_or_descriptive': '#DDCC77',
 'perturbation_or_band_ablation': '#88CCEE',
 'reference_validation': '#117733'}

FONT_PT = {'title': 10,
 'axis_label': 9,
 'tick': 8,
 'annotation': 8,
 'panel_letter': 11,
 'axis': 9,
 'annot': 7,
 'panel': 11}

HATCHES = {'not_reported': '//', 'intracranial': 'xx', 'abstract_only': '..'}

INSPECTION_BASELINE_COLORS = {'no_inspection': '#BDBDBD', 'some_inspection': '#4D4D4D'}

INSPECTION_CORPUS_COLORS = {'None': '#D9EEF9',
 'not_assessed': '#EEEEEE',
 'partially': '#9FD3F1',
 'matches_known_physiology': '#56B4E9',
 'yes': '#1F78B4'}

JUDGEMENT_COLORS = {'more': '#009E73', 'less': '#CC79A7', 'not tested': '#F3F4F6'}

LADDER_COLORS = {'addressed': '#9FD8C3', 'partly': '#F6EE9A', 'not': '#D4D4D4', 'separate': '#FFFFFF'}

METRIC_MARKERS = {'accuracy': 'o', 'balanced accuracy': '^', 'F1': 'D', 'AUROC': 's'}

REFERENCE_COLORS = {'human_reference': '#6B7280', 'source_reported': '#4D4D4D', 'interval': '#9CA3AF'}

SCOPE_COLORS = {'EEG': '#332288', 'non-EEG': '#AAAAAA'}

SINGLE_COLUMN_IN = 3.5039370078740157

SPLIT_COLORS = {'within-subject': '#E69F00',
 'pooled': '#D55E00',
 'cross-subject': '#0072B2',
 'multiple': '#009E73',
 'unclear': '#999999',
 'not_applicable': '#CCCCCC',
 'multiple/paired': '#009E73',
 'n/a': '#CCCCCC',
 'cross-dataset': '#AA4499'}

SPLIT_COLOR_KEY = {'within-subject': 'split_within',
 'pooled': 'split_pooled',
 'cross-subject': 'split_cross',
 'multiple': 'split_multiple',
 'unclear': 'split_unclear',
 'n/a': 'split_na'}

SPLIT_MARKERS = {'within-subject': '^',
 'pooled': 'v',
 'cross-subject': 'o',
 'multiple/paired': 'D',
 'unclear': 's',
 'n/a': 'x'}

STYLE_GUIDE_FONTS = {'title': 10, 'axis_label': 9, 'tick': 8, 'annotation': 7, 'panel_letter': 11}

TABLE_FONT_PT = 8

VERDICT_COLORS = {'reported': '#009E73',
 'not_reported': '#BBBBBB',
 'contradicted': '#CC79A7',
 'disputed': '#FFFFFF',
 'unclear': '#E5E5E5'}

VERDICT_HATCH = {'reported': '',
 'not_reported': '//',
 'contradicted': 'xx',
 'disputed': '..',
 'unclear': '\\\\'}

WIDTH_IN = {'single_column': 3.5039370078740157, 'double_column': 7.204724409448819}

def apply_compact_style():
    """Style-guide typography for multi-panel review figures (call after apply_style)."""
    plt.rcParams.update({
        'font.family':     'sans-serif',
        'font.sans-serif': ['DejaVu Sans'],
        'font.size':        9,
        'axes.labelsize':   9,
        'axes.titlesize':   10,
        'xtick.labelsize':  8,
        'ytick.labelsize':  8,
        'legend.fontsize':  8,
        'axes.linewidth':   0.8,
        'lines.linewidth':  1.5,
    })


def apply_style_print():
    """apply_style() followed by the print-size font settings of the review."""
    apply_style()
    plt.rcParams.update({
        'font.family':     'sans-serif',
        'font.sans-serif': ['DejaVu Sans'],
        'font.size':        FONT_PT['tick'],
        'axes.titlesize':   FONT_PT['title'],
        'axes.labelsize':   FONT_PT['axis_label'],
        'xtick.labelsize':  FONT_PT['tick'],
        'ytick.labelsize':  FONT_PT['tick'],
        'legend.fontsize':  FONT_PT['annotation'],
        'legend.title_fontsize': FONT_PT['annotation'],
        'axes.labelpad':    4,
        'savefig.pad_inches': 0.05,
        'lines.linewidth':  1.5,
        'lines.markersize': 5,
    })


def draw_table(rows, columns, width_in=None, font_pt=None, char_in=None,
               line_in=None, pad_in=0.05, title=None, header_fc=None, edge=None,
               extra_bottom_in=0.0):
    """Draw a text table as a figure, laid out in inches so the text is legible.

    rows     : list of dicts; each value is either a string or (string, facecolor, hatch)
    columns  : list of (header, key, width_fraction)
    extra_bottom_in : blank space (inches) left below the table for data panels.
    Returns (fig, ax, height_in) where height_in is the total figure height.
    """
    import textwrap
    from matplotlib.patches import Rectangle
    width_in = width_in or DOUBLE_COLUMN_IN
    font_pt = font_pt or TABLE_FONT_PT
    char_in = char_in or font_pt * 0.58 / 72.0     # average glyph width, DejaVu Sans
    line_in = line_in or font_pt * 1.32 / 72.0
    header_fc = header_fc or COLORS['table_header']
    edge = edge or COLORS['table_edge']

    def wrap(txt, wfrac):
        n = max(6, int((wfrac * width_in - 2 * pad_in) / char_in))
        return '\n'.join(textwrap.fill(p, n, break_long_words=False) if p else '' for p in str(txt).split('\n'))

    def unpack(v):
        return v if isinstance(v, tuple) else (v, 'white', None)

    hdr = [wrap(h, w) for h, _, w in columns]
    hh = max(t.count('\n') + 1 for t in hdr) * line_in + 2 * pad_in
    body = []
    for r in rows:
        cells = [unpack(r.get(k, '')) for _, k, _ in columns]
        texts = [wrap(c[0], w) for c, (_, _, w) in zip(cells, columns)]
        rh = max(t.count('\n') + 1 for t in texts) * line_in + 2 * pad_in
        body.append((cells, texts, rh, r.get('_bold', False), r.get('_span')))
    title_h = (line_in * 1.6 if title else 0)
    height = title_h + hh + sum(b[2] for b in body) + extra_bottom_in
    fig = plt.figure(figsize=(width_in, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width_in); ax.set_ylim(0, height); ax.set_axis_off()
    y = height
    if title:
        ax.text(0, y - 0.02, title, va='top', ha='left', fontsize=font_pt + 1, fontweight='bold')
        y -= title_h
    x = 0
    for t, (_, _, w) in zip(hdr, columns):
        ax.add_patch(Rectangle((x, y - hh), w * width_in, hh, facecolor=header_fc, edgecolor=edge, lw=0.6))
        ax.text(x + pad_in, y - pad_in, t, va='top', ha='left', fontsize=font_pt, fontweight='bold')
        x += w * width_in
    y -= hh
    for cells, texts, rh, bold, span in body:
        if span is not None:   # full-width group label row
            txt, fc, _ = unpack(span)
            ax.add_patch(Rectangle((0, y - rh), width_in, rh, facecolor=fc, edgecolor=edge, lw=0.6))
            ax.text(pad_in, y - pad_in, wrap(txt, 0.97), va='top', ha='left', fontsize=font_pt, fontstyle='italic')
            y -= rh
            continue
        x = 0
        for (txt, fc, hatch), t, (_, _, w) in zip(cells, texts, columns):
            ax.add_patch(Rectangle((x, y - rh), w * width_in, rh, facecolor=fc, edgecolor=edge, lw=0.6, hatch=hatch))
            ax.text(x + pad_in, y - pad_in, t, va='top', ha='left', fontsize=font_pt,
                    fontweight='bold' if bold else 'normal')
            x += w * width_in
        y -= rh
    return fig, ax, height
