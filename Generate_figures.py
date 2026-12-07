"""Generate ten research figures from verified CSDS465 analysis CSVs (PNG only)."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
SEVERITIES = ['light', 'moderate', 'severe']
METRICS = {'roc_auc': 'ROC-AUC', 'recall': 'Recall', 'f1': 'F1', 'accuracy': 'Accuracy'}
COMBOS = ['Resize → JPEG', 'Crop → JPEG', 'Blur → JPEG', 'Resize → Blur', 'Crop → Resize → JPEG', 'Blur → Resize → JPEG', 'Resize → WebP', 'Crop → WebP', 'Blur → WebP']
PAIRS = ['Resize / JPEG', 'Crop / JPEG', 'Blur / JPEG', 'Resize / Blur', 'Resize / WebP', 'Crop / WebP', 'Blur / WebP']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':12,'axes.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white','legend.frameon':False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir', type=Path, default=ROOT/'results'/'analysis')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results'/'figures')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    def read(name, rows):
        df = pd.read_csv(args.analysis_dir / name)
        assert len(df) == rows, f'{name}: expected {rows} rows, got {len(df)}'
        return df

    master = read('master_results.csv',78).set_index('condition',verify_integrity=True)
    ci = read('bootstrap_condition_intervals.csv',78).set_index('condition',verify_integrity=True)
    interaction = read('combined_interaction_analysis.csv',108)
    order = read('order_statistical_comparisons.csv',21)
    sensitivity = read('order_sensitivity_by_severity.csv',12)
    hist = read('confidence_histograms.csv',7800)
    quality = read('quality_performance_data.csv',59)
    corr = read('quality_performance_correlations.csv',32)
    assert set(master.index)==set(ci.index)
    assert master['threshold'].nunique()==1
    threshold = master['threshold'].iloc[0]
    for metric in METRICS:
        assert np.allclose(master[metric],ci.loc[master.index,metric],atol=1e-8,rtol=0)

    def save(fig, name):
        path = args.output_dir / f'{name}.png'
        fig.savefig(path,dpi=300,bbox_inches='tight',facecolor='white')
        plt.close(fig)
        assert path.stat().st_size > 0
        saved.append(path)
        print(f'Saved: {path}')

    def line(ax, x, names, metric, label, **kwargs):
        ax.plot(x, master.loc[names,metric], marker='o', label=label, **kwargs)

    def performance(ax,metric):
        ax.axhline(master.loc['baseline',metric],ls='--',color='0.45',lw=1,label='Baseline')
        ax.set_ylabel(METRICS[metric]); ax.set_ylim(0,1.04); ax.grid(alpha=.2)

    # 01: Compression codecs, matched nominal quality (not matched bitrate).
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    q=[90,70,50,30]
    for ax, metric in zip(axes,['roc_auc','recall']):
        for codec in ['jpeg','webp']:
            line(ax,q,[f'{codec}_q{x}' for x in q],metric,codec.upper())
        performance(ax,metric); ax.set_xticks(q); ax.invert_xaxis(); ax.set_xlabel('Nominal compression quality'); ax.legend()
    fig.suptitle('JPEG and WebP compression robustness')
    save(fig,'01_jpeg_vs_webp')

    # 02: Reconstruction interpolation.
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    scales=[75,50,25]
    for ax, metric in zip(axes,['roc_auc','recall']):
        for method in ['nearest','bilinear','bicubic','lanczos']:
            line(ax,scales,[f'resize_{s}_{method}' for s in scales],metric,method.title())
        performance(ax,metric); ax.set_xticks(scales); ax.invert_xaxis(); ax.set_xlabel('Downsample scale (%)'); ax.legend(fontsize=9)
    fig.suptitle('Resize scale and reconstruction interpolation')
    save(fig,'02_resize_interpolation')

    # 03: Crop and blur, each with AUC and recall.
    fig, axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,x,names,title,xlabel in [(axes[0],[90,75,60],[f'crop_{s}' for s in [90,75,60]],'Center crop','Retained area (%)'),(axes[1],[.5,1,2],['blur_sigma_0p5','blur_sigma_1p0','blur_sigma_2p0'],'Gaussian blur','Sigma (pixels)')]:
        for metric in ['roc_auc','recall']:
            line(ax,x,names,metric,METRICS[metric]); ax.axhline(master.loc['baseline',metric],ls='--',color='0.6',lw=.8)
        ax.set(title=title,xlabel=xlabel,ylabel='Score',ylim=(0,1.04)); ax.set_xticks(x); ax.grid(alpha=.2); ax.legend()
    axes[0].invert_xaxis(); fig.suptitle('Cropping and Gaussian blur (dashed: baseline scores)')
    save(fig,'03_crop_and_blur')

    # 04: Direct versus sequential JPEG at the same final nominal quality.
    fig, axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    q=[70,50,30]; first=[90,70,50]
    for ax,metric in zip(axes,['roc_auc','recall']):
        line(ax,q,[f'jpeg_q{x}' for x in q],metric,'Direct JPEG')
        line(ax,q,[f'recompress_q{a}_q{b}' for a,b in zip(first,q)],metric,'Sequential JPEG')
        performance(ax,metric); ax.set_xticks(q); ax.invert_xaxis(); ax.set_xlabel('Final JPEG quality'); ax.legend()
    fig.suptitle('Direct JPEG versus recompression (90→70, 70→50, 50→30)')
    save(fig,'04_jpeg_recompression')

    # 05: Combined performance heatmaps, fixed common scale.
    combined=master[master.experiment_group=='combined']
    assert len(combined)==27
    fig,axes=plt.subplots(1,2,figsize=(11,6),layout='constrained')
    for ax,metric in zip(axes,['roc_auc','recall']):
        mat=combined.pivot(index='family_id',columns='severity',values=metric).loc[[f'C{i}' for i in range(1,10)],SEVERITIES].to_numpy()
        im=ax.imshow(mat,vmin=0,vmax=1,cmap='viridis',aspect='auto')
        ax.set_xticks(range(3),[s.title() for s in SEVERITIES]); ax.set_yticks(range(9),[f'C{i+1}  {n}' for i,n in enumerate(COMBOS)] if ax is axes[0] else [f'C{i}' for i in range(1,10)])
        ax.set_title(f'{METRICS[metric]} (baseline {master.loc["baseline",metric]:.3f})')
        for i,j in np.ndindex(mat.shape): ax.text(j,i,f'{mat[i,j]:.3f}',ha='center',va='center',color='white' if mat[i,j]<.55 else 'black',fontsize=10)
    fig.colorbar(im,ax=axes,shrink=.8,label='Score'); fig.suptitle('Combined degradation performance')
    save(fig,'05_combined_performance')

    # 06: Additive interaction; asterisk = pointwise CI excludes zero.
    a=interaction[interaction.metric=='roc_auc']; assert len(a)==27
    idx=[f'C{i}' for i in range(1,10)]
    mat=a.pivot(index='combination_id',columns='severity',values='interaction_score').loc[idx,SEVERITIES].to_numpy()*100
    cls=a.pivot(index='combination_id',columns='severity',values='interaction_classification').loc[idx,SEVERITIES].to_numpy()
    lim=np.abs(mat).max(); fig,ax=plt.subplots(figsize=(8,6),layout='constrained')
    im=ax.imshow(mat,vmin=-lim,vmax=lim,cmap='RdBu_r',aspect='auto')
    ax.set_xticks(range(3),[s.title() for s in SEVERITIES]); ax.set_yticks(range(9),[f'C{i+1}  {n}' for i,n in enumerate(COMBOS)])
    for i,j in np.ndindex(mat.shape):
        star='*' if cls[i,j] in ['amplification','attenuation'] else ''
        ax.text(j,i,f'{mat[i,j]:+.2f}{star}',ha='center',va='center',color='white' if abs(mat[i,j])>.65*lim else 'black')
    fig.colorbar(im,ax=ax,label='Additional ROC-AUC loss (pp)')
    ax.set_title('Departure from additive ROC-AUC loss\n* Pointwise 95% paired bootstrap CI excludes zero')
    save(fig,'06_interaction_heatmap')

    # 07: Forest plot with exact saved paired intervals.
    order=order.assign(severity=pd.Categorical(order.severity,SEVERITIES,ordered=True)).sort_values(['family_id','severity'])
    fig,ax=plt.subplots(figsize=(9,8),layout='constrained')
    for i,(_,r) in enumerate(order.iterrows()):
        v,l,u=100*r[['delta_roc_auc','delta_roc_auc_ci_lower','delta_roc_auc_ci_upper']].to_numpy(dtype=float)
        color='C0' if l>0 or u<0 else '0.5'
        ax.hlines(i,l,u,color=color,lw=1.8); ax.plot(v,i,'o',color=color,ms=5)
    ax.axvline(0,ls='--',color='0.35'); ax.set_yticks(range(21),[f'{r.family_id}  {PAIRS[int(r.family_id[1:])-1]} — {str(r.severity).title()}' for r in order.itertuples()]); ax.invert_yaxis(); ax.grid(axis='x',alpha=.2)
    ax.set_xlabel('Reverse minus forward ROC-AUC (percentage points)'); ax.set_title('Transformation-order effects with pointwise 95% paired bootstrap CIs')
    save(fig,'07_order_forest_plot')

    # 08: Average absolute order effects by severity.
    fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
    for metric in METRICS:
        sub=sensitivity[sensitivity.metric==metric].set_index('severity').loc[SEVERITIES]
        ax.plot([s.title() for s in SEVERITIES],100*sub.mean_absolute_difference,marker='o',label=METRICS[metric])
    ax.set(ylabel='Mean absolute difference (pp)',xlabel='Severity',title='Transformation-order sensitivity across seven pairs'); ax.set_ylim(bottom=0); ax.grid(alpha=.2); ax.legend()
    save(fig,'08_order_sensitivity')

    # 09: Class-normalized score histograms, including the frozen threshold.
    examples=[('baseline','Baseline'),('jpeg_q30','JPEG Q30'),('c3_blur_jpeg_moderate','Blur → JPEG (moderate)'),('t3_jpeg_blur_moderate','JPEG → Blur (moderate)')]
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained',sharex=True,sharey=True)
    for ax,(name,title) in zip(axes.flat,examples):
        for label,display in [(0,'Real'),(1,'AI-generated')]:
            d=hist[(hist.condition==name)&(hist.label==label)].sort_values('bin_left'); assert len(d)==50 and np.isclose(d.fraction.sum(),1)
            edges=np.r_[d.bin_left.to_numpy(),d.bin_right.iloc[-1]]
            ax.stairs(d.fraction,edges,label=display,lw=1.8)
        ax.axvline(threshold,ls='--',color='0.3',label=f'Threshold {threshold:.3f}')
        ax.set_title(f'{title}\nRecall {master.loc[name,"recall"]:.1%}'); ax.set_xlim(0,1); ax.set_ylim(0,1.03); ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=9); fig.supxlabel('Predicted AI probability'); fig.supylabel('Fraction within true class per bin'); fig.suptitle('Prediction score shifts under degradation')
    save(fig,'09_probability_distribution')

    # 10: Descriptive condition-level quality correlations.
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    overall=corr[corr.experiment_group=='all_degradations']
    for i,(qmetric,qlabel) in enumerate([('mean_finite_psnr','Mean finite PSNR (dB)'),('mean_ssim','Mean SSIM')]):
        for j,metric in enumerate(['roc_auc','recall']):
            ax=axes[i,j]
            for group,label,marker in [('individual','Individual','o'),('combined','Combined','s'),('transformation_order','Reverse order','^')]:
                d=quality[quality.experiment_group==group]; ax.scatter(d[qmetric],d[metric],label=label,marker=marker,s=30,alpha=.75)
            r=overall[(overall.quality_metric==qmetric)&(overall.performance_metric==metric)].iloc[0]
            ax.set(xlabel=qlabel,ylabel=METRICS[metric],title=f'Spearman ρ = {r.spearman_rho:.3f}',ylim=(0,1.04)); ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=9); fig.suptitle('Image fidelity and detector performance (59 conditions; descriptive)')
    save(fig,'10_quality_performance')

    assert len(saved)==10 and all(p.is_file() for p in saved)
    print('\nFIGURE GENERATION COMPLETED')
    print(f'PNG figures generated: {len(saved)}')
    print(f'Output directory: {args.output_dir.resolve()}')
    print('Resolution: 300 DPI | No model inference performed.')


if __name__=='__main__':
    main()
