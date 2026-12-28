"""Shared look of all figures: placed at \\textwidth of IEEEtran (516 pt = 7.14 in) without scaling, Inter Tight, at most 10 pt."""
import glob, os, matplotlib as mpl, numpy as np
mpl.use('Agg')
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap as LSC, to_rgb, to_rgba
for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts') + '/*.ttf'): fm.fontManager.addfont(f)
W = 516 / 72.27; INK, NAVY, STEEL, PALEB = '#1B2A41', '#274060', '#5B7FA8', '#DDE6EF'; CRIM, RUST, OCHRE, GOLD = '#8C2F39', '#B9543C', '#B67A1F', '#E6BE6A'; SAGE, PALEG = '#56786A', '#DFE8E1'; PARCH, SAND, GREY, LGREY = '#FAF5EA', '#EAD9B5', '#76818E', '#C9CFD6'
FIRE = LSC.from_list('fire', ['#5E1A2B', '#8C2F39', '#B9543C', '#D98A45', '#EBBE6B', '#F8E8BC']); BLUES = LSC.from_list('ink', ['#FBF8F0', '#DCE4EC', '#A9BCD1', '#6A8AAF', '#35557F', '#1B2A41']); SIG = LSC.from_list('sig', ['#274060', '#7D9ABA', '#F7F3EA', '#D9956B', '#8C2F39']); WARM = LSC.from_list('warm', ['#FBF8F0', '#F3DFB3', '#E2AE62', '#BF643F', '#8C2F39', '#5E1A2B'])
LIGHT = LSC.from_list('light', ['#FDFBF5', '#F9ECD0', '#F2D3A8', '#E7B08C', '#DB9080']); CAUSE = [CRIM, STEEL, OCHRE]; SHAPE = ['o', 's', 'D']; FAM = 'Inter Tight'


def setup(base=8.5, small=8, big=9.5):
    mpl.rcParams.update({'font.family': FAM, 'font.size': base, 'axes.labelsize': base, 'axes.titlesize': big, 'xtick.labelsize': small, 'ytick.labelsize': small, 'legend.fontsize': small, 'mathtext.fontset': 'custom', 'mathtext.rm': FAM, 'mathtext.it': FAM + ':italic', 'mathtext.bf': FAM + ':bold', 'mathtext.fallback': 'stixsans', 'text.color': INK, 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.linewidth': .7, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.4, 'ytick.major.size': 2.4, 'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8, 'axes.labelpad': 2, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 600, 'figure.dpi': 200, 'axes.titlelocation': 'left', 'axes.titlepad': 3, 'svg.fonttype': 'none', 'hatch.linewidth': .5})


def lum(c): r = np.array(to_rgb(c)); r = np.where(r <= .04045, r / 12.92, ((r + .055) / 1.055) ** 2.4); return float(r @ [.2126, .7152, .0722])


def ink(c, on='#FFFFFF', least=5.2):
    """darker shade of a series colour that stays readable as text on the given background"""
    c = np.array(to_rgb(c)); f = 1.
    while (lum(on) + .05) / (lum(c * f) + .05) < least: f -= .02
    return tuple(c * f)


def letter(ax, s, title='', dx=0, dy=3.5, size=9.5, gap=4.):
    """subfigure label and short descriptive title above the axes, outside the plot area, always the same gap between the two"""
    from matplotlib.textpath import TextPath; from matplotlib.font_manager import FontProperties as FP
    ax.annotate(f'({s})', (0, 1), xycoords='axes fraction', xytext=(dx, dy), textcoords='offset points', fontsize=size, fontweight='bold', ha='left', va='bottom', annotation_clip=False); w = TextPath((0, 0), f'({s})', size=size, prop=FP(family=FAM, weight='bold')).get_extents().x1
    if title: ax.annotate(title, (0, 1), xycoords='axes fraction', xytext=(dx + w + gap, dy), textcoords='offset points', fontsize=size - .5, fontweight=600, ha='left', va='bottom', annotation_clip=False)


def outline_of(kind, x, y, r):
    """circle, square or diamond of about equal area"""
    from matplotlib.patches import Circle, Rectangle, Polygon
    if kind == 'o': return Circle((x, y), r)
    if kind == 's': a = .89 * r; return Rectangle((x - a, y - a), 2 * a, 2 * a)
    a = 1.26 * r; return Polygon([(x, y - a), (x + a, y), (x, y + a), (x - a, y)])


def cause_mark(ax, x, y, r, q, z=10, lw=.45, sep=.25, sign=1):
    """posterior of the three causes as shares of a mark whose outline names the most probable cause: circle fire, square gateway, diamond own fault"""
    from matplotlib.patches import Wedge
    k = SHAPE[int(np.argmax(q))]; c = outline_of(k, x, y, r); c.set(fc='none', ec='none'); ax.add_patch(c); th = 90.
    for w, col in zip(q, CAUSE): p = Wedge((x, y), 1.5 * r, *((th, th + 360 * w) if sign < 0 else (th - 360 * w, th)), fc=col, ec='white', lw=sep, zorder=z); ax.add_patch(p); p.set_clip_path(c); th += -360 * w if sign > 0 else 360 * w
    e = outline_of(k, x, y, r); e.set(fc='none', ec=INK, lw=lw, zorder=z + .2, joinstyle='miter'); ax.add_patch(e)


def stored(name, build):
    """arrays behind a figure: built once from the caches, afterwards read from the results folder"""
    f = f'results/figdata_{name}.npy'
    if not os.path.exists(f): np.save(f, np.array(build(), dtype=object), allow_pickle=True)
    return np.load(f, allow_pickle=True).item()


def shade(c, f): c = np.array(to_rgb(c)); return tuple(c + (1 - c) * f) if f > 0 else tuple(c * (1 + f))


def relief(seed=4, n=256):
    """faint shaded relief used as a paper-like map background"""
    from scipy.ndimage import gaussian_filter as gf, zoom
    g = np.random.default_rng(seed); z = sum(gf(g.standard_normal((n, n)), s, mode='wrap') * s ** 1.35 for s in (3, 6, 12, 24)); y, x = np.gradient(z / z.std()); h = (1 - .9 * x + .9 * y) / np.sqrt(1 + 3 * (x ** 2 + y ** 2)); return (h - h.min()) / (h.max() - h.min())


PAPER = LSC.from_list('paper', ['#E3DCCB', '#F3EEE1', '#FCFAF4'])


def firemap(ax, y, ext=(0, 64, 64, 0), lines=True, bg=None, vmax=1., lw=.45, outline=1.0, up=4, burnt=None, contour=INK):
    """isochrone map: burnt area coloured by arrival time on pale relief"""
    from scipy.ndimage import zoom, gaussian_filter as gf
    if bg is not None: ax.imshow(bg, extent=ext, cmap=PAPER, vmin=0, vmax=1, zorder=0, interpolation='bilinear')
    m = (y <= vmax) if burnt is None else burnt; f = np.where(m, np.clip(y, 0, vmax), np.nan); from scipy.ndimage import distance_transform_edt as edt
    if m.any(): i = edt(~m, return_distances=False, return_indices=True); g = f[i[0], i[1]]; Z = zoom(gf(g, .6), up, order=1); M = zoom(gf(m.astype(float), .55), up, order=1); ax.imshow(np.ma.array(Z, mask=M < .5), extent=ext, cmap=FIRE, vmin=0, vmax=vmax, zorder=1, interpolation='bilinear'); n = 64 * up; X = np.linspace(ext[0], ext[1], n); Y = np.linspace(ext[3], ext[2], n)
    if m.any() and lines: ax.contour(X, Y, np.where(M >= .5, Z, np.nan), np.linspace(.15, .9, 5) * vmax, colors='white', linewidths=lw, zorder=2, alpha=.85)
    if m.any() and outline: ax.contour(X, Y, M, [.5], colors=[contour], linewidths=outline, zorder=3)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_xticks([]); ax.set_yticks([])
