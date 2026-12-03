# figures other than the maps: set-up plan, pumping schedule, T and S samples, time series and
# cross sections

import logging
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mimage
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, OffsetImage, TextArea

from . import boundaries, schedule

CM = 1.0 / 2.54
BADGE_ICON = Path(__file__).resolve().parents[1] / 'logo' / 'HydroTHEIS_badge.png'
BADGE_PT = 14

# the NBC colours used across the app suite
DEFAULT_COLOURS = {
    'Point 1': '#0089D0',
    'Point 2': '#CC004C',
    'Point 3': '#0DB14B',
    'Pumping': '#F37021',
    'Bores': '#2B2B2B',
    'Uncertainty shading': '#808080',
}
TIME_COLOURS = ['#0DB14B', '#0089D0', '#6460AA', '#CC004C', '#F37021', '#FCB711']
BOUNDARY_STYLE = {boundaries.NO_FLOW: dict(color='#6B4E2E', ls='-', lw=2.4),
                  boundaries.CONSTANT_HEAD: dict(color='#0089D0', ls='-', lw=2.4)}

_have = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ['Arial', 'Liberation Sans'] if f in _have), 'DejaVu Sans')
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
STYLE = {
    'font.family': 'sans-serif',
    'font.sans-serif': [FONT],
    'font.size': 8,
    'axes.labelsize': 8,
    'axes.titlesize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'legend.frameon': False,
    'axes.linewidth': 0.6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.direction': 'inout',
    'ytick.direction': 'inout',
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'mathtext.default': 'regular',
    'lines.linewidth': 1.2,
}
plt.rcParams.update(STYLE)


# %% panel letters (as in the Hydrochem Workbench)
PANEL_LABELS = {'(a)': '({})', 'a)': '{})', 'a': '{}', 'a.': '{}.', 'A': '{}'}
PANEL_LABEL_POS = ['Top left, inside the panel', 'Top right, inside the panel',
                   'Top left, above the panel', 'Top right, above the panel']


def panel_letters(axs, style=None, pos=PANEL_LABEL_POS[0], size=9.0):
    # style is a key of PANEL_LABELS (None for no letters). Inside: on a light backing so it stays
    # readable over data or imagery
    if not style or style not in PANEL_LABELS:
        return
    right = 'right' in pos
    inside = 'inside' in pos
    for k, ax in enumerate(axs):
        letter = chr(ord('a') + k)
        if style == 'A':
            letter = letter.upper()
        text = PANEL_LABELS[style].format(letter)
        if inside:
            x, y, va = (0.96 if right else 0.04), 0.95, 'top'
        else:
            x, y, va = (1.0 if right else 0.0), 1.02, 'bottom'
        ax.text(x, y, text, transform=ax.transAxes, ha='right' if right else 'left', va=va, fontsize=size,
                zorder=40, bbox=dict(fc='white', ec='none', pad=1.2, alpha=0.85) if inside else None)


# %% badge
def add_badge(fig, x, y, transform):
    # 'Made using HydroTHEIS, Dylan Irvine' with the app icon, right-aligned at (x, y). Text only if the icon is missing
    try:
        img = mimage.imread(BADGE_ICON)
    except (FileNotFoundError, OSError):
        img = None
    parts = [TextArea('Made using HydroTHEIS, Dylan Irvine', textprops=dict(fontsize=6, color='0.5'))]
    if img is not None:
        parts.append(OffsetImage(img, zoom=BADGE_PT / img.shape[0]))
    packed = HPacker(children=parts, align='center', pad=0, sep=3)
    fig.add_artist(AnnotationBbox(packed, (x, y), xycoords=transform, box_alignment=(1, 0.5),
                                  frameon=False, pad=0, annotation_clip=False))


def add_watermark(fig):
    # the badge bottom right, in a strip below the plot so it can be cropped off
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    below = fig.transFigure + mtransforms.ScaledTranslation(0, -(BADGE_PT / 2 + 4) / 72, fig.dpi_scale_trans)
    add_badge(fig, box.x1 / width, box.y0 / height, below)


def _fig(w_cm, h_cm):
    return plt.figure(figsize=(w_cm * CM, h_cm * CM))


# %% set-up plan
def plan(bores, points=(), section=None, lines=(), box=None, geographic=False, unit='m', colours=None,
         labels=True):
    # bores: list of (name, a, b) in input coordinates; points: (name, a, b); section: (a0, b0, a1, b1)
    # lines: list of (name, kind, a0, b0, a1, b1); box: (amin, amax, bmin, bmax) for the map
    c = colours or DEFAULT_COLOURS
    fig = _fig(16, 11)
    ax = fig.add_axes([0.11, 0.12, 0.62, 0.8])
    allx = [b[1] for b in bores] + [p[1] for p in points]
    ally = [b[2] for b in bores] + [p[2] for p in points]
    if section is not None:
        allx += [section[0], section[2]]
        ally += [section[1], section[3]]
    if box is not None:
        allx += [box[0], box[1]]
        ally += [box[2], box[3]]
    x0, x1, y0, y1 = min(allx), max(allx), min(ally), max(ally)
    span = max(x1 - x0, y1 - y0, 1e-6)
    pad = 0.08 * span
    xlim = (x0 - pad, x1 + pad)
    ylim = (y0 - pad, y1 + pad)
    handles = []
    if box is not None:
        ax.add_patch(matplotlib.patches.Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2],
                                                  fill=False, ec='0.6', ls='--', lw=0.8))
        handles.append(Line2D([], [], color='0.6', ls='--', lw=0.8, label='Map extent'))
    for name, kind, a0, b0, a1, b1 in lines:
        # extend the line across the plot
        da, db = a1 - a0, b1 - b0
        L = math.hypot(da, db)
        if L == 0:
            continue
        far = 4 * span / L
        st = BOUNDARY_STYLE[kind]
        ax.plot([a0 - far * da, a1 + far * da], [b0 - far * db, b1 + far * db], **st, zorder=2)
        ax.plot([a0, a1], [b0, b1], 'o', color=st['color'], ms=3, zorder=2)
    for kind in {ln[1] for ln in lines}:
        handles.append(Line2D([], [], **BOUNDARY_STYLE[kind], label=f'{kind} boundary'))
    ax.plot([b[1] for b in bores], [b[2] for b in bores], 'o', ms=5, mfc=c['Pumping'], mec='k', mew=0.5, zorder=5)
    handles.append(Line2D([], [], ls='', marker='o', ms=5, mfc=c['Pumping'], mec='k', mew=0.5, label='Pumping bore'))
    if labels and len(bores) <= 25:
        for name, a, b in bores:
            ax.annotate(name, (a, b), xytext=(3, 3), textcoords='offset points', fontsize=6.5)
    pc = [c['Point 1'], c['Point 2'], c['Point 3']]
    for i, (name, a, b) in enumerate(points):
        ax.plot(a, b, '^', ms=6, mfc='white', mec=pc[i % 3], mew=1.4, zorder=6)
        ax.annotate(name, (a, b), xytext=(3, -9), textcoords='offset points', fontsize=6.5, color=pc[i % 3])
    if points:
        handles.append(Line2D([], [], ls='', marker='^', ms=6, mfc='white', mec='0.3', mew=1.2, label='Time series point'))
    if section is not None:
        ax.plot([section[0], section[2]], [section[1], section[3]], color='0.25', lw=1.0, ls=(0, (4, 2)), zorder=4)
        ax.annotate('A', (section[0], section[1]), xytext=(-8, 2), textcoords='offset points', fontsize=8,
                    fontweight='bold')
        ax.annotate("A'", (section[2], section[3]), xytext=(3, 2), textcoords='offset points', fontsize=8,
                    fontweight='bold')
        handles.append(Line2D([], [], color='0.25', lw=1.0, ls=(0, (4, 2)), label='Cross section'))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if geographic:
        lat0 = 0.5 * (ylim[0] + ylim[1])
        ax.set_aspect(1.0 / max(math.cos(math.radians(lat0)), 0.01))
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
    else:
        ax.set_aspect('equal')
        ax.set_xlabel(f'Easting or x ({unit})')
        ax.set_ylabel(f'Northing or y ({unit})')
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)
    ax.ticklabel_format(useOffset=False, style='plain')
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.03, 1.0), borderaxespad=0)
    return fig


# %% schedule
def pumping(stages, t_end, time_unit, time_factor, rate_unit, rate_factor, colours=None, by_bore=True):
    c = colours or DEFAULT_COLOURS
    fig = _fig(16, 6.5)
    ax = fig.add_axes([0.1, 0.18, 0.62, 0.72])
    t = np.linspace(0.0, t_end, 2001)
    edges = sorted({0.0, t_end} | {float(x) for tt, _ in stages.values() for x in tt if x <= t_end})
    t = np.unique(np.r_[t, edges, np.nextafter(np.array(edges), -np.inf)])
    t = t[(t >= 0) & (t <= t_end)]
    total = np.zeros_like(t)
    names = list(stages)
    for i, b in enumerate(names):
        q = schedule.rate_at(*stages[b], t)
        total += q
        if by_bore and len(names) <= 10:
            ax.plot(t / time_factor, q / rate_factor, lw=0.9, color=TIME_COLOURS[i % len(TIME_COLOURS)], label=b,
                    drawstyle='steps-post')
    ax.plot(t / time_factor, total / rate_factor, lw=1.6, color=c['Pumping'], label='Total', drawstyle='steps-post')
    ax.axhline(0, color='0.5', lw=0.5)
    ax.set_xlim(0, t_end / time_factor)
    ax.set_xlabel(f'Time ({time_unit})')
    ax.set_ylabel(f'Pumping rate ({rate_unit})')
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))
    return fig


# %% samples of T and S
def samples(T, S, T0, S0, t_unit, t_factor, p_lo, p_hi):
    fig = _fig(16, 8)
    ax = fig.add_axes([0.1, 0.16, 0.42, 0.74])
    ax.scatter(np.asarray(T) / t_factor, S, s=6, color='#F37021', alpha=0.6, lw=0)
    ax.plot(T0 / t_factor, S0, 'D', ms=6, mfc='k', mec='white', mew=0.8, label='Input (median)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(f'Transmissivity, T ({t_unit})')
    ax.set_ylabel('Storage coefficient, S')
    ax.legend(loc='lower right')
    ax2 = fig.add_axes([0.62, 0.16, 0.34, 0.74])
    d = np.sqrt(np.asarray(T) / np.asarray(S))
    ax2.hist(np.log10(np.asarray(T) / np.asarray(S)), bins=30, color='0.6')
    ax2.set_xlabel('log$_{10}$ diffusivity, T/S (m²/d)')
    ax2.set_ylabel('Samples')
    lo, hi = np.percentile(np.log10(d * d), [p_lo, p_hi])
    for v in (lo, hi):
        ax2.axvline(v, color='k', lw=0.8, ls='--')
    ax2.axvline(np.log10(T0 / S0), color='k', lw=1.2)
    return fig


# %% time series
def time_series(times, results, names, time_unit, time_factor, dd_unit, dd_factor, p_lo, p_hi, central_label,
                stages=None, rate_unit='', rate_factor=1.0, invert=True, colours=None, log_time=False):
    c = colours or DEFAULT_COLOURS
    pc = [c['Point 1'], c['Point 2'], c['Point 3']]
    with_q = stages is not None
    fig = _fig(16, 11 if with_q else 8)
    if with_q:
        axq = fig.add_axes([0.1, 0.70, 0.62, 0.22])
        ax = fig.add_axes([0.1, 0.12, 0.62, 0.52], sharex=axq)
    else:
        ax = fig.add_axes([0.1, 0.16, 0.62, 0.76])
    tt = np.asarray(times) / time_factor
    handles = []
    for i, name in enumerate(names):
        col = pc[i % 3]
        if results['low'] is not None:
            ax.fill_between(tt, results['low'][i] / dd_factor, results['high'][i] / dd_factor, color=col,
                            alpha=0.18, lw=0)
        ax.plot(tt, results['central'][i] / dd_factor, color=col, lw=1.5)
        handles.append(Line2D([], [], color=col, lw=1.5, label=name))
    if results['low'] is not None:
        handles.append(matplotlib.patches.Patch(color='0.6', alpha=0.35, lw=0,
                                                label=f'{p_lo:g}th to {p_hi:g}th percentile'))
    handles.append(Line2D([], [], color='none', label=f'Lines: {central_label[0].lower() + central_label[1:]}'))
    ax.set_ylabel(f'Drawdown ({dd_unit})')
    ax.set_xlabel(f'Time ({time_unit})')
    lo = 0.0
    top = np.nanmax([np.nanmax(results['high'] if results['high'] is not None else results['central']), 0.0])
    bottom = np.nanmin([np.nanmin(results['low'] if results['low'] is not None else results['central']), 0.0])
    ax.set_ylim(bottom / dd_factor, max(top / dd_factor * 1.05, 1e-6))
    if invert:
        ax.invert_yaxis()
    if log_time:
        ax.set_xscale('log')
        ax.set_xlim(tt[tt > 0].min(), tt.max())
    else:
        ax.set_xlim(0, tt.max())
    ax.axhline(0, color='0.5', lw=0.5)
    if with_q:
        t = np.asarray(times)
        total = sum(schedule.rate_at(*stages[b], t) for b in stages)
        axq.plot(tt, total / rate_factor, color=c['Pumping'], lw=1.2, drawstyle='steps-post')
        axq.set_ylabel(f'Total pumping\n({rate_unit})')
        axq.tick_params(labelbottom=False)
        axq.axhline(0, color='0.5', lw=0.5)
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.74, 0.64 if with_q else 0.92))
    fig._panels = [axq, ax] if with_q else [ax]
    return fig


# %% cross section
def section(dist, times, results, time_unit, time_factor, dist_unit, dist_factor, dd_unit, dd_factor, p_lo, p_hi,
            central_label, near=(), invert=True, end_labels=('A', "A'"), crossings=()):
    fig = _fig(16, 8.5)
    ax = fig.add_axes([0.1, 0.14, 0.62, 0.74])
    d = np.asarray(dist) / dist_factor
    handles = []
    for j, t in enumerate(times):
        col = TIME_COLOURS[j % len(TIME_COLOURS)]
        if results['low'] is not None:
            ax.fill_between(d, results['low'][:, j] / dd_factor, results['high'][:, j] / dd_factor, color=col,
                            alpha=0.15, lw=0)
        ax.plot(d, results['central'][:, j] / dd_factor, color=col, lw=1.4)
        handles.append(Line2D([], [], color=col, lw=1.4, label=f't = {t / time_factor:g} {time_unit}'))
    if results['low'] is not None:
        handles.append(matplotlib.patches.Patch(color='0.6', alpha=0.3, lw=0,
                                                label=f'{p_lo:g}th to {p_hi:g}th percentile'))
    handles.append(Line2D([], [], color='none', label=f'Lines: {central_label[0].lower() + central_label[1:]}'))
    top_v = results['high'] if results['high'] is not None else results['central']
    low_v = results['low'] if results['low'] is not None else results['central']
    top = max(float(np.nanmax(top_v)), 0.0) / dd_factor
    bottom = min(float(np.nanmin(low_v)), 0.0) / dd_factor
    ax.set_ylim(bottom, max(top * 1.08, 1e-6))
    if invert:
        ax.invert_yaxis()
    ax.set_xlim(d.min(), d.max())
    ax.axhline(0, color='0.5', lw=0.5)
    for name, a in near:
        ax.axvline(a / dist_factor, color='0.75', lw=0.6, ls=':', zorder=0)
    if near:
        handles.append(Line2D([], [], color='0.75', lw=0.6, ls=':', label='Bore on or near the line'))
    for name, kind, a in crossings:
        st = BOUNDARY_STYLE[kind]
        ax.axvline(a / dist_factor, color=st['color'], lw=2.0, zorder=5)
        ax.annotate(name, (a / dist_factor, 1.0), xycoords=('data', 'axes fraction'), xytext=(3, -3),
                    textcoords='offset points', ha='left', va='top', fontsize=7, color=st['color'])
    for kind in sorted({c_[1] for c_ in crossings}):
        handles.append(Line2D([], [], **BOUNDARY_STYLE[kind], label=f'{kind} boundary'))
    ax.set_xlabel(f'Distance along the section from {end_labels[0]} ({dist_unit})')
    ax.set_ylabel(f'Drawdown ({dd_unit})')
    ax.annotate(end_labels[0], (0, 1.01), xycoords='axes fraction', ha='left', va='bottom', fontweight='bold')
    ax.annotate(end_labels[1], (1, 1.01), xycoords='axes fraction', ha='right', va='bottom', fontweight='bold')
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.74, 0.88))
    return fig
