"""Shema tristopenjske zgradbe modelov TabPFN-3.5 in TabICL (slika fig:shema).

Lastna risba po opisih v qu2025tabicl (razd. 3), grinsztajn2026tabpfn3 (razd. 2.1) in
jager2026tabpfn35 (razd. 3); ne vsebuje podatkov.
Zagon (iz repozitorija z besedilom): python rezultati/shema_modelov.py slike
"""
import os, sys
os.environ.setdefault('SOURCE_DATE_EPOCH', '1793145600')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

C1, C2, INK, MUTED, LIGHT = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e1e0d9'
TRAIN, TEST = '#cfe0f6', '#fbd9cb'
plt.rcParams.update({'font.size': 8.5, 'text.color': INK})
fig, ax = plt.subplots(figsize=(5.6, 2.12))
S, G = 0.52, 0.14                 # stranica in razmik kvadratkov
ROWS = [('u', y) for y in (4, 3, 2)] + [('t', y) for y in (0.75, -0.25)]
yy = {i: y * (S + G) for i, (_, y) in enumerate(ROWS)}


def cell(x, y, kind, w=S, dim=False):
    face, edge = (TRAIN, C1) if kind == 'u' else (TEST, C2)
    ax.add_patch(Rectangle((x, y), w, S, facecolor='white' if dim else face, edgecolor=LIGHT if dim else edge, lw=0.9, zorder=2))


def arrow(a, b, col=INK, rad=0.0, style='-|>', lw=0.9):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=7, lw=lw, color=col,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0, zorder=4))


def flow(x0, x1):
    y = 1.95 * (S + G) + S / 2
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle='simple,head_length=5,head_width=8,tail_width=2.5',
                                 color=MUTED, lw=0, zorder=1))


# 1. znotraj stolpca: poudarjen drugi stolpec
X1 = 0.0
for i, (k, _) in enumerate(ROWS):
    for j in range(4):
        cell(X1 + j * (S + G), yy[i], k, dim=j != 1)
xc = X1 + 1 * (S + G) + S / 2
for i, j_ in ((0, 1), (1, 2)):
    arrow((xc, yy[i] + 0.12), (xc, yy[j_] + S - 0.12), style='<|-|>')
arrow((xc, yy[2] + 0.12), (xc, yy[3] + S - 0.1))
arrow((xc + 0.17, yy[2] + 0.12), (xc + 0.17, yy[4] + S - 0.1), rad=-0.0)
flow(2.85, 3.3)

# 2. znotraj vrstice: poudarjena druga vrstica
X2 = 3.5
for i, (k, _) in enumerate(ROWS):
    for j in range(4):
        cell(X2 + j * (S + G), yy[i], k, dim=i != 1)
for j in range(3):
    arrow((X2 + j * (S + G) + S - 0.12, yy[1] + S / 2), (X2 + (j + 1) * (S + G) + 0.12, yy[1] + S / 2), style='<|-|>')
flow(6.35, 6.8)

# 3. med vrsticami: en vektor na vrstico
X3, W = 7.0, 1.15
for i, (k, _) in enumerate(ROWS):
    cell(X3, yy[i], k, w=W)
    ax.text(X3 + W / 2, yy[i] + S / 2, 'vrstica' if k == 'u' else '?', ha='center', va='center', fontsize=7.5, color=INK, zorder=5)
xr = X3 + W
for a, b in ((0, 1), (1, 2)):
    arrow((X3 + 0.12, yy[a]), (X3 + 0.12, yy[b] + S), style='<|-|>', lw=0.7)
for i in (0, 1, 2):
    arrow((xr, yy[i] + S / 2), (xr + 0.02, yy[3] + S / 2 + 0.1 - 0.07 * i), rad=-0.55 + 0.1 * i)
flow(8.95, 9.4)

# izhod: verjetnosti razredov testnih vrstic
for i, h in ((3, (0.7, 0.2, 0.1)), (4, (0.15, 0.25, 0.6))):
    for c, v in enumerate(h):
        ax.add_patch(Rectangle((9.65 + 0.3 * c, yy[i]), 0.22, 0.52 * v / 0.7, facecolor=C2, edgecolor='none', zorder=2))
    ax.plot([9.6, 10.55], [yy[i], yy[i]], color=MUTED, lw=0.7)
ax.text(10.07, yy[2] + 0.1, 'verjetnosti\nrazredov', ha='center', va='bottom', fontsize=8, linespacing=1.1)

top = yy[0] + S + 0.22
for x, t in ((X1 + 1.25, '1. znotraj stolpca'), (X2 + 1.25, '2. znotraj vrstice'), (X3 + W / 2 + 0.1, '3. med vrsticami')):
    ax.text(x, top, t, ha='center', va='bottom', fontsize=8.5, color=INK)
ax.text(-0.25, (yy[0] + yy[2] + S) / 2, 'učne vrstice', rotation=90, ha='center', va='center', color=INK, fontsize=8)
ax.text(-0.25, (yy[3] + yy[4] + S) / 2, 'testne', rotation=90, ha='center', va='center', color=INK, fontsize=8)
ax.set_xlim(-0.5, 10.95); ax.set_ylim(-0.3, top + 0.4); ax.set_aspect('equal'); ax.axis('off')
fig.subplots_adjust(0, 0, 1, 1)
fig.savefig(os.path.join(sys.argv[1], 'shema_modelov.pdf'))
