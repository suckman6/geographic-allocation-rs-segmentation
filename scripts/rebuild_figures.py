"""Rebuild six plot encodings and four frozen table exports; no data estimation or model calls."""
import argparse
import csv
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import plot_encodings as enc

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / 'figure_data'

def rows(name):
    with (PUB / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def rebuild(output):
    output.mkdir(parents=True, exist_ok=True)
    enc.OUT = output
    enc.SRC = output
    enc.FIG = output / 'figures'
    enc.FIG.mkdir(exist_ok=True)
    oem = {r['fold_id']: {'Feature': float(r['feature_allocation_cv_mean']),
                         'CM-Feature': float(r['cm_allocation_cv_mean']),
                         'Spatial quota': float(r['ssr_allocation_cv_mean'])} for r in rows('oem_fold_statistics.csv')}
    enc.make_figure(rows('figure1_lca_population_cv.csv'), oem)
    plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 11, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    bars = rows('figure3_bar_mapping.csv')
    for r in bars:
        r['mean_pp'] = float(r['mean_pp'])
    enc.figure3(bars)
    pairs, means = rows('figure5_seed_mapping.csv'), rows('figure5_fold_mapping.csv')
    for r in pairs + means:
        for field in ['segformer_effect_pp', 'deeplab_effect_pp']:
            r[field] = float(r[field])
    enc.figure5(pairs, means)
    points = []

    def save(fig, name):
        enc.save(fig,name)

    # Figure 2: the same20 frozen direct/CM condition effects, with unchanged units.
    values = rows('budget_split_effects.csv')
    conditions = [('initial split','b005'), ('initial split','b010'), ('initial split','b020'),
                  ('second split','b005'), ('second split','b010')]
    fig, axes = plt.subplots(2, 1, figsize=(5.5,5.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.16,right=.97,bottom=.17,top=.84,hspace=.34)
    for ax, metric, letter in zip(axes,['Overall','Macro-geography'],['A','B']):
        ax.set_title(f'{letter}  {metric} mIoU',loc='left',fontweight='bold')
        ax.axhline(0,color='#555555',lw=.85)
        ax.set_ylim(-5,5); ax.set_yticks([-4,-2,0,2,4]); ax.set_ylabel('Effect (pp)')
        ax.grid(axis='y',color='#eeeeee',lw=.5); ax.set_axisbelow(True)
        ax.axvline(2.5,color='#cccccc',ls=':',lw=.8)
        for x,(split,budget) in enumerate(conditions):
            r = next(r for r in values if (r['split'],r['budget'],r['metric'])==(split,budget,metric))
            for field, offset, color, marker in [('primary_effect',-.12,enc.BLUE,'o'),('matched_effect',.12,enc.ORANGE,'s')]:
                v=float(r[field]); ax.scatter(x+offset,v,s=35,c=color,marker=marker,zorder=3)
                points.append({'figure':2,'condition':split,'budget':budget,'metric':metric,'field':field,'value_pp':v})
            v=float(r['primary_effect'])
            ax.annotate(f'{v:+.2f}',(x-.12,v),xytext=(0,8 if v>=0 else -12),textcoords='offset points',ha='center',fontsize=9)
        ax.set_xticks(range(5),['Initial\n5%','Initial\n10%','Initial\n20%','Second\n5%','Second\n10%'])
    axes[1].set_xlabel('Geographic condition / retained training budget',labelpad=9)
    fig.legend(handles=[Line2D([],[],marker='o',ls='',color=enc.BLUE,label='SSR+Feature - Feature'),
                        Line2D([],[],marker='s',ls='',color=enc.ORANGE,label='SSR+Feature - CM-Feature')],
               loc='upper left',bbox_to_anchor=(.16,.99),frameon=False,fontsize=9)
    save(fig,'figure2_budget_response_readable')
    # Figure 4: all20 fold-class means and paired sample SDs, read verbatim.
    classes=['background','building','woodland','water','road']; folds=[f'fold_{i:02d}' for i in range(1,5)]
    cs=rows('s18_class_fold_effects.csv')
    values=np.array([[float(next(r for r in cs if (r['fold'],r['class'])==(f,c))['effect_mean_pp']) for c in classes] for f in folds])
    limit=np.abs(values).max()
    cmap=LinearSegmentedColormap.from_list('signed',['#b95726','#fffaf5','#246a9d'])
    fig, ax=plt.subplots(figsize=(7.6,4.0))
    im=ax.pcolormesh(np.arange(6)-.5,np.arange(5)-.5,values,cmap=cmap,norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),rasterized=False)
    ax.set_xlim(-.5,4.5); ax.set_ylim(3.5,-.5)
    for i,f in enumerate(folds):
        for j,c in enumerate(classes):
            r=next(r for r in cs if (r['fold'],r['class'])==(f,c))
            ax.text(j,i,f"{float(r['effect_mean_pp']):+.2f}\n±{float(r['paired_sample_sd_pp']):.2f}",ha='center',va='center',fontsize=11,color='white' if abs(values[i,j])>limit*.55 else '#111111')
            points.append({'figure':4,'fold':f,'class':c,'mean_pp':float(r['effect_mean_pp']),'paired_sd_pp':float(r['paired_sample_sd_pp'])})
    ax.set_xticks(range(5),[c.title() for c in classes]);ax.set_yticks(range(4),['F01','F02','F03','F04'])
    ax.tick_params(length=0,pad=8);ax.set_title('SSR+Feature - Feature: class IoU (pp)',loc='left',pad=14,fontweight='bold')
    cb=fig.colorbar(im,ax=ax,fraction=.04,pad=.035);cb.set_label('Mean paired effect (pp)');cb.solids.set_rasterized(False)
    fig.text(.08,.035,'All five classes; mean ± paired sample SD, n=3 seeds per fold.',fontsize=9)
    fig.subplots_adjust(left=.08,right=.92,bottom=.17,top=.86)
    save(fig,'figure_class_effect_heatmap')
    (output/'graphic_checks.json').write_text(json.dumps(enc.GRAPHIC_CHECKS,indent=2),encoding='utf-8')
    (output/'reconstruction_points.json').write_text(json.dumps(points,indent=2),encoding='utf-8')
    return {'figures_rebuilt':5,'figure6':'generated separately from frozen R2-B fold_summary.csv by r2c_build_assets.py and PGFPlots',
            'tables_regenerated':0,'new_model_results':False,'new_selection':False,'new_bootstrap':False,
            'frozen_means_and_sd_read':True,'pdf_byte_identity_not_required':True}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(rebuild(args.output.resolve()),indent=2))
