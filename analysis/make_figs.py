# Paper 11 figures (vector PDF + PNG preview). Run from paper11/: python plots/make_figs.py
import json, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
os.makedirs('figures', exist_ok=True)
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.edgecolor': '#52514e', 'axes.linewidth': 0.6,
                     'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.labelcolor': '#0b0b0b', 'pdf.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False, 'hatch.color': 'white', 'hatch.linewidth': 0.8})
BLUE, ORANGE, INK, GRID = '#2a78d6', '#eb6834', '#52514e', '#e6e5e1'
MM = 1 / 25.4


def save(f, name):
    f.savefig(f'figures/{name}.pdf', bbox_inches='tight')
    f.savefig(f'figures/{name}.png', dpi=200, bbox_inches='tight')
    plt.close(f)


NAMES = {'LL_8': 'Log-likelihood', 'FDG_8': 'Fast-DetectGPT', 'BINO_8': 'Binoculars', 'LRANK_8': 'Log-rank',
         'LUM_8': 'Shuffle gap', 'QT': 'Surprise tail (QT)', 'TB': 'Cross-model tail (TB)',
         'CLC_eng': 'Round trip (eng)', 'CLC_hin': 'Round trip (hin)', 'CLC_fra': 'Round trip (fra)',
         'MPC': 'Multi-pivot (MPC)', 'P (BINO8+FDG8+MPC)': 'Proposed fusion P'}

# ---------------- Fig 1: pipeline
f, ax = plt.subplots(figsize=(174 * MM, 50 * MM))
ax.set_xlim(0, 174); ax.set_ylim(0, 48); ax.axis('off')


def box(x, y, w, h, t, fc='#f0efec', ec=INK, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.5', fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=7, weight='bold' if bold else 'normal')


def arr(x1, y1, x2, y2):
    ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='->', lw=0.7, color=INK))


box(2, 19, 22, 10, 'Bangla text')
box(32, 35, 52, 10, 'Binoculars\n(observer + performer LLM)')
box(32, 19, 52, 10, 'Fast-DetectGPT\n(curvature, observer LLM)')
box(32, 3, 52, 10, 'Round trip ben→X→ben (NLLB)\nchrF, X in {eng, hin, fra}')
for yy in (40, 24, 8):
    arr(24, 24, 32, yy)
box(94, 35, 28, 10, 'percentile rank')
box(94, 19, 28, 10, 'percentile rank')
box(94, 3, 28, 10, 'mean of the three\npivot ranks (MPC)')
for yy in (40, 24, 8):
    arr(84, yy, 94, yy)
box(132, 17, 40, 14, 'P = mean of the\nthree family scores\n(no labels, no weights)', fc='#cde2fb', ec=BLUE, bold=True)
for yy in (40, 24, 8):
    arr(122, yy, 132, 24)
save(f, 'fig1_pipeline')

# ---------------- Fig 2: genre confound
g = json.load(open('results/g2h2_summary.json'))['G']
f, (a, b) = plt.subplots(1, 2, figsize=(174 * MM, 60 * MM), gridspec_kw={'width_ratios': [1, 2.2]})
v = [g['genre_auc_full'], g['genre_auc_matched']]
bars = a.bar([0, 1], v, width=0.55, color=[ORANGE, BLUE], edgecolor='white')
bars[0].set_hatch('////')
for i, x in enumerate(v):
    a.text(i, x - 0.07, f'{x:.3f}', ha='center', fontsize=7.5, color='white', weight='bold')
a.axhline(0.5, color=INK, lw=0.6, ls='--')
a.text(-0.45, 0.52, 'chance', fontsize=7, color=INK, ha='left')
a.set_xticks([0, 1], ['All clean\ntexts', 'G2\nmatched'])
a.set_ylim(0, 1.05); a.set_ylabel('AUROC of a genre-only classifier')
a.set_title('(a) Genre alone predicts the label', fontsize=8, loc='left')
raw = {'LL': 0.496, 'FDG': 0.647, 'BINO': 0.603, 'LRANK': 0.492, 'LUM': 0.535}  # map_results.md, 1.7B, all clean texts
fair = g['zero_shot_matched']
ks = list(raw); x = np.arange(len(ks)); w = 0.36
b.bar(x - w / 2 - 0.01, [raw[k] for k in ks], w, color=ORANGE, hatch='////', edgecolor='white',
      label='All clean texts (genre-confounded)')
b.bar(x + w / 2 + 0.01, [fair[k] for k in ks], w, color=BLUE, edgecolor='white', label='G2 (genre-matched)')
b.axhline(0.5, color=INK, lw=0.6, ls='--'); b.set_ylim(0, 0.95)
b.set_xticks(x, ['Log-\nlikelihood', 'Fast-\nDetectGPT', 'Binoculars', 'Log-rank', 'Shuffle\ngap'])
b.set_ylabel('Pooled AUROC (Qwen3-1.7B scorer)')
b.legend(frameon=False, fontsize=7, loc='upper right')
b.set_title('(b) Zero-shot detectors once genre is controlled', fontsize=8, loc='left')
save(f, 'fig2_genre_confound')

# ---------------- Fig 3: per-generator heatmap (8B scorers)
R = pd.read_csv('results/tables/g2_per_generator.csv')
cols = ['LL_8', 'LRANK_8', 'FDG_8', 'BINO_8', 'QT', 'CLC_eng', 'MPC', 'P (BINO8+FDG8+MPC)']
M = R[cols].values.T
cmap = matplotlib.colors.LinearSegmentedColormap.from_list('b', ['#f7f6f2', '#9ec5f4', '#2a78d6', '#0d366b'])
f, ax = plt.subplots(figsize=(174 * MM, 74 * MM))
im = ax.imshow(M, cmap=cmap, vmin=0.4, vmax=1.0, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7,
                color='white' if M[i, j] > 0.8 else '#0b0b0b')
ax.set_xticks(range(len(R)), [gn.replace(' ', '\n', 1) + f'\n(n={n})' for gn, n in zip(R.gen, R.n)], fontsize=7)
ax.set_yticks(range(len(cols)), [NAMES[c] for c in cols])
ax.axhline(len(cols) - 1.5, color='white', lw=2.5)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
cb = f.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.set_label('AUROC vs all 611 human texts', fontsize=7); cb.outline.set_visible(False)
save(f, 'fig3_per_generator')

# ---------------- Fig 4: ablation forest plot
A = pd.read_csv('results/tables/g2_all_methods.csv').set_index('method')
rows = [('P (BINO8+FDG8+MPC)', 'P: Binoculars + Fast-DetectGPT + MPC'), ('R (P+QT)', 'P + surprise tail (R)'),
        ('eng only (BINO8+FDG8+CLC_eng)', 'single pivot: English'), ('hin only', 'single pivot: Hindi'),
        ('fra only', 'single pivot: French'), ('−MPC (BINO8+FDG8)', 'without round trip'),
        ('−FDG (BINO8+MPC)', 'without Fast-DetectGPT'), ('−BINO (FDG8+MPC)', 'without Binoculars'),
        ('S (BINO8+FDG8+TB)', 'round trip replaced by cross-model tail'),
        ('Q (BINO8+FDG8+QT)', 'round trip replaced by surprise tail'),
        ('P with 1.7B scorers', 'P with Qwen3-1.7B scorers'), ('QT', 'surprise tail alone'), ('MPC', 'MPC alone')]
f, ax = plt.subplots(figsize=(130 * MM, 82 * MM))
y = np.arange(len(rows))[::-1]
for yi, (k, lab) in zip(y, rows):
    r = A.loc[k]; ok = r.ci_lo > 0; c = BLUE if ok else INK
    ax.plot([r.ci_lo, r.ci_hi], [yi, yi], color=c, lw=1.4, solid_capstyle='round')
    ax.plot(r.gain_vs_BINO8, yi, 'o' if ok else 's', ms=5, color=c, mec='white', mew=0.8)
    ax.text(0.078, yi, f'{r.macro:.3f}', va='center', fontsize=7, color='#0b0b0b')
ax.axvline(0, color=INK, lw=0.6, ls='--')
ax.set_yticks(y, [l for _, l in rows]); ax.set_xlim(-0.17, 0.09)
ax.text(0.078, len(rows) - 0.4, 'macro', fontsize=7, color=INK)
ax.tick_params(axis='y', length=0)
ax.set_xlabel('Gain in macro AUROC over Binoculars-8B (0.817), 95% bootstrap CI')
ax.grid(axis='x', color=GRID, lw=0.5); ax.set_axisbelow(True)
save(f, 'fig4_ablation')

# ---------------- Fig 5: correlation matrix
C = pd.read_csv('results/tables/g2_spearman.csv', index_col=0)
cmap2 = matplotlib.colors.LinearSegmentedColormap.from_list('b2', ['#f7f6f2', '#86b6ef', '#1c5cab'])
f, ax = plt.subplots(figsize=(112 * MM, 96 * MM))
im = ax.imshow(C.values, cmap=cmap2, vmin=0, vmax=1)
for i in range(len(C)):
    for j in range(len(C)):
        ax.text(j, i, f'{C.values[i, j]:.2f}', ha='center', va='center', fontsize=6.5,
                color='white' if C.values[i, j] > 0.7 else '#0b0b0b')
lab = [NAMES[c] for c in C.columns]
ax.set_xticks(range(len(C)), lab, rotation=45, ha='right'); ax.set_yticks(range(len(C)), lab)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
cb = f.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label('Spearman correlation (all 1,222 G2 texts)', fontsize=7); cb.outline.set_visible(False)
save(f, 'fig5_correlation')
print('figures done')
