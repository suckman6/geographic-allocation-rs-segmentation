"""Portable copies of plot encodings only; no selector or model code."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
BLUE, ORANGE, GREEN = '#0072B2', '#D55E00', '#009E73'
INK = '#1F2933'
FOLDS = [f'fold_{i:02d}' for i in range(1,5)]
FOLD_STYLE = dict(zip(FOLDS, [(BLUE,'o'), (ORANGE,'s'), ('#009E73','^'), ('#CC79A7','D')]))
GRAPHIC_CHECKS = {}
SRC = Path('.')
OUT = Path('.')
FIG = Path('.')
GRID = '#D0D5DD'
CONFIG = {'font_family': 'DejaVu Serif', 'font_size_pt': 11, 'label_size_pt': 11, 'annotation_size_pt': 10, 'pdf_fonttype': 42, 'png_dpi': 140, 'actual_size_preview_dpi': 110, 'manuscript_linewidth_tex_pt': 390, 'tex_pt_per_in': 72.27, 'figure3_size_in': [5.5, 6.15], 'figure3_xlim_pp': [-6, 6], 'figure3_ticks_pp': [-6, -3, 0, 3, 6], 'figure5_size_in': [5.5, 5.7], 'figure5_xy_limits_pp': [-11, 9], 'figure5_ticks_pp': [-10, -5, 0, 5], 'figure5_equal_aspect': True, 'comparator_colors': {'Feature': '#0072B2', 'CM-Feature': '#D55E00'}, 'fold_styles': {'fold_01': {'color': '#0072B2', 'marker': 'o'}, 'fold_02': {'color': '#D55E00', 'marker': 's'}, 'fold_03': {'color': '#009E73', 'marker': '^'}, 'fold_04': {'color': '#CC79A7', 'marker': 'D'}}, 'no_whiskers': True, 'no_regression': True, 'no_new_significance_tests': True}
def save(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for ax in fig.axes for t in ax.texts]
    outside = [t.get_text() for t in texts if not fig.bbox.contains(*t.get_window_extent(renderer).get_points()[0]) or not fig.bbox.contains(*t.get_window_extent(renderer).get_points()[1])]
    assert not outside, ('FIGURE_TEXT_CLIPPING', outside)
    fig.savefig(SRC / 'figures' / (name + '.pdf'))
    fig.savefig(OUT / (name + '.png'), dpi=600)
    physical_scale = (CONFIG['manuscript_linewidth_tex_pt'] / CONFIG['tex_pt_per_in']) / fig.get_size_inches()[0]
    fig.savefig(OUT / (name + '_actual_size.png'), dpi=110 * physical_scale)
    GRAPHIC_CHECKS[name] = {'annotations_within_canvas': True, 'vector_pdf': True,
                            'canvas_in': list(fig.get_size_inches()), 'minimum_annotation_font_pt': 10,
                            'final_width_in': CONFIG['manuscript_linewidth_tex_pt'] / CONFIG['tex_pt_per_in'],
                            'final_annotation_font_pt': 10 * physical_scale}
    plt.close(fig)

def figure3(bars):
    fig, axes = plt.subplots(2, 1, figsize=CONFIG['figure3_size_in'], sharex=True)
    fig.subplots_adjust(left=.115, right=.97, top=.925, bottom=.18, hspace=.30)
    for ax, panel, letter in zip(axes, ['Overall', 'Macro-geography'], ['A', 'B']):
        ax.set_title(f'{letter}  {panel} mIoU effect', loc='left', fontweight='bold', pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#e7e7e7', linewidth=.45)
        ax.axvline(0, c='#333333', lw=.95, zorder=2)
        ax.set_xlim(CONFIG['figure3_xlim_pp'])
        ax.set_xticks(CONFIG['figure3_ticks_pp'])
        ax.set_ylim(3.58, -.58)
        ax.set_yticks(range(4), [f'F{i:02d}' for i in range(1, 5)])
        ax.tick_params(axis='y', length=0, pad=7)
        ax.tick_params(axis='x', labelbottom=True)
        for i, f in enumerate(FOLDS):
            for label, offset, color in [('Feature', -.165, BLUE), ('CM-Feature', .165, ORANGE)]:
                value = next(r['mean_pp'] for r in bars if r['panel'] == panel and r['fold'] == f and r['comparator'] == label)
                assert -6 < value < 6
                artist = ax.barh(i + offset, value, height=.26, color=color, linewidth=.35,
                                 edgecolor='#333333', hatch='////' if label=='CM-Feature' else None, zorder=3)
                assert artist.patches[0].get_x() == 0 and artist.patches[0].get_width() == value
                ax.text(value + (.14 if value >= 0 else -.14), i + offset, f'{value:+.2f}',
                        ha='left' if value >= 0 else 'right', va='center', fontsize=10, color='#222222')
    axes[1].set_xlabel('SSR+Feature minus comparator (pp)', labelpad=8)
    # Vertical order is a redundant identity cue; avoids a crowded top legend.
    fig.legend(handles=[Patch(facecolor=BLUE, edgecolor='#333333', label='Primary: Feature comparator — upper bar'),
                        Patch(facecolor=ORANGE, edgecolor='#333333', hatch='////', label='Secondary: historical CM-Feature — lower bar')],
               loc='lower left', bbox_to_anchor=(.115, .018), ncol=1, frameon=False,
               handlelength=1.4, labelspacing=.55)
    GRAPHIC_CHECKS['figure3_points']=[dict(r) for r in bars]
    save(fig, 'figure3_diverging_effects')

def figure5(pairs, means):
    fig, ax = plt.subplots(figsize=CONFIG['figure5_size_in'])
    fig.subplots_adjust(left=.155, right=.97, bottom=.29, top=.92)
    ax.set_title('SSR+Feature − CM-Feature: Overall mIoU', loc='left', fontsize=11, pad=12)
    ax.set_xlim(CONFIG['figure5_xy_limits_pp']); ax.set_ylim(CONFIG['figure5_xy_limits_pp'])
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks(CONFIG['figure5_ticks_pp']); ax.set_yticks(CONFIG['figure5_ticks_pp'])
    ax.set_axisbelow(True); ax.grid(color='#eeeeee', linewidth=.45)
    ax.plot([-11, 9], [-11, 9], c='#aaaaaa', lw=.7, linestyle='--', zorder=1)
    ax.axvline(0, c='#555555', lw=.85, zorder=2); ax.axhline(0, c='#555555', lw=.85, zorder=2)
    # Legend encodes small versus large; fold identity is shape+color+mean label.
    offsets = {'fold_01': (9, -14), 'fold_02': (9, 10), 'fold_03': (10, -13), 'fold_04': (-10, 10)}
    for f in FOLDS:
        color, marker = FOLD_STYLE[f]
        rs = [r for r in pairs if r['fold'] == f]
        for r in rs:
            ax.scatter(r['segformer_effect_pp'], r['deeplab_effect_pp'], s=28, c=color,
                       marker=marker, alpha=.72, linewidth=.65, edgecolors=color, zorder=3)
        mean = next(r for r in means if r['fold'] == f)
        x, y = mean['segformer_effect_pp'], mean['deeplab_effect_pp']
        ax.scatter(x, y, s=112, c=color, marker=marker, edgecolors='#222222', linewidth=.65, zorder=5)
        dx, dy = offsets[f]
        ax.annotate(f'F{int(f[-2:]):02d}', (x, y), xytext=(dx, dy), textcoords='offset points',
                    ha='left' if dx > 0 else 'right', va='center', fontsize=10, fontweight='bold', zorder=6)
    ax.set_xlabel('SegFormer-B2 effect (pp)', labelpad=8)
    ax.set_ylabel('DeepLabV3+–ResNet50 effect (pp)', labelpad=8)
    fig.legend(handles=[Line2D([], [], marker=m, ls='', color=c, markersize=7, label=f'F{int(f[-2:]):02d}') for f, (c, m) in FOLD_STYLE.items()],
               loc='lower center', bbox_to_anchor=(.56, .16), ncol=4, frameon=False,
               handlelength=1, columnspacing=1.1, handletextpad=.4)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color='#777777', alpha=.72, markersize=4, label='Paired seed (n = 12)'),
                        Line2D([], [], marker='o', ls='', color='#555555', markeredgecolor='#222222', markersize=8, label='Fold mean (n = 4)'),
                        Line2D([], [], c='#aaaaaa', ls='--', lw=.7, label='Equal effects (y = x)')],
               loc='lower left', bbox_to_anchor=(.155, .018), ncol=1, frameon=False,
               handlelength=1.5, labelspacing=.55)
    GRAPHIC_CHECKS['figure5_points']={'pairs':pairs,'means':means}
    save(fig, 'figure5_learner_agreement')

def make_figure(primary_rows, oem):
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.labelsize": 10,
                         "axes.titlesize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "legend.fontsize": 8.5, "pdf.fonttype":42,"axes.edgecolor": "#98A2B3", "axes.linewidth": 0.7,
                         "savefig.facecolor": "white"})
    colors = {"Feature": BLUE, "CM-Feature": ORANGE, "SSR+Feature": GREEN}
    markers = {"Feature": "o", "CM-Feature": "s", "SSR+Feature": "^"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw={"width_ratios": [1.08, 1.0]}, constrained_layout=True)
    budget_index = {"b005": 0, "b010": 1, "b020": 2}
    condition_offset = {"initial": -0.13, "second": 0.13}
    for row in primary_rows:
        label = row["method"]
        x = budget_index[row["budget"]] + condition_offset[row["condition"]]
        face = colors[label] if row["condition"] == "initial" else "white"
        axes[0].scatter([x], [float(row["population_cv"])], marker=markers[label], s=44,
                        facecolor=face, edgecolor=colors[label], linewidth=0.85,
                        label=label if row["condition"] == "initial" and row["budget"] == "b005" else None,
                        zorder=3)
    axes[0].set_xticks(range(3), ["5%", "10%", "20%"])
    axes[0].set_xlabel("LandCover.ai budget")
    axes[0].set_ylabel("Allocation CV")
    axes[0].set_title("(a) LandCover.ai", loc="left", color=INK,pad=34)
    axes[0].set_ylim(0, 0.9)
    method_legend = axes[0].legend(frameon=False,loc='lower left',bbox_to_anchor=(-.04,1.005),ncol=3,fontsize=8.1,handletextpad=.2,columnspacing=.55)
    axes[0].add_artist(method_legend)
    condition_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=INK, markeredgecolor=INK,
               markersize=5, label="Initial split"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=INK,
               markersize=5, label="Second split"),
    ]
    axes[0].legend(handles=condition_handles, frameon=False, loc="center right", bbox_to_anchor=(1.02, 0.26),
                   fontsize=8.1, title="Condition", title_fontsize=8.1)
    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(axis="y", color=GRID, alpha=0.45, linewidth=0.55)
        axis.set_axisbelow(True)
    folds = ["F01", "F02", "F03", "F04", "F05"]
    for offset, label in enumerate(("Feature", "CM-Feature", "Spatial quota")):
        x = np.arange(5) + (offset - 1) * 0.15
        axes[1].scatter(x, [oem[fold][label] for fold in folds], marker={"Feature": "o", "CM-Feature": "s", "Spatial quota": "^"}[label],
                        s=36, color={"Feature": BLUE, "CM-Feature": ORANGE, "Spatial quota": GREEN}[label],
                        edgecolor="white", linewidth=0.4, label=label, zorder=3)
    axes[1].set_xticks(range(5), folds)
    axes[1].set_xlabel("OpenEarthMap held-out fold")
    axes[1].set_ylabel("Allocation CV")
    axes[1].set_title("(b) OpenEarthMap", loc="left", color=INK,pad=34)
    axes[1].set_ylim(0, 0.9)
    axes[1].legend(frameon=False,loc='lower left',bbox_to_anchor=(-.04,1.005),ncol=3,fontsize=8.1,handletextpad=.2,columnspacing=.55)
    # Capture the actual scatter offsets (not just input values) for R1 audit.
    GRAPHIC_CHECKS['figure1_points']={
        'left': [[float(x),float(y)] for collection in axes[0].collections for x,y in collection.get_offsets()],
        'right': [[float(x),float(y)] for collection in axes[1].collections for x,y in collection.get_offsets()]}
    target = FIG / "final_locked_Fig1_allocation_geometry"
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(target.with_suffix(".pdf"), bbox_inches="tight", metadata={"Creator": "STRS final locked manuscript"})
    fig.savefig(target.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(target.with_suffix(".svg"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    return str(target.with_suffix(".pdf")).replace("\\", "/")
