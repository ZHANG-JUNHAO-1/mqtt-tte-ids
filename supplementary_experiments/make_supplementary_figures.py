"""Produce print-ready figures. Smoke outputs carry an explicit warning."""
import argparse
import os
from design import HERE, CELLS, target
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'outputs'/'mpl-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analyze_supplementary import analyze


def figures(smoke, root=None):
    if root is None:
        root = target(smoke)
    rows,_,_ = analyze(smoke, root)
    names = ['tte','quantile','uniform','random','matched','independent']
    labels = ['TTE','Quantile','Uniform','Random','Matched MLP','Independent quantile']
    colors = ['#006F67','#466BA4','#A95A26','#91486A','#545862','#866DB0']
    for k in [8,32]:
        fig,axs = plt.subplots(2,2,figsize=(11.4,6.6),layout='constrained')
        for ax,(ds,pr) in zip(axs.flat,CELLS):
            group = [r for r in rows if (r['dataset'],r['protocol'])==(ds,pr)]
            ref = np.array([r['macro_f1'] for r in group if r['model']=='raw'])
            for j,method in enumerate(names):
                v = np.array([r['macro_f1'] for r in group if r['model']==f'{method}_{k}'])
                delta = (v-ref)*100
                ax.scatter(delta,np.full(len(v),j),s=14,color=colors[j],alpha=.34)
                ax.scatter(delta.mean(),j,s=52,color=colors[j],marker='D')
            ax.axvline(0,ls='--',color='#737881',lw=.9)
            ax.set_yticks(range(len(names)),labels)
            ax.set_ylim(5.65,-.65)
            ax.set_title(('MQTTset' if ds=='mqttset' else 'MQTT-IoT-IDS2020')+' / '+pr,loc='left')
            ax.spines[['top','right','left']].set_visible(False)
            ax.grid(axis='x',alpha=.17)
        fig.suptitle(('SMOKE TEST ONLY  |  ' if smoke else '')+f'Macro-F1 change vs. raw MLP  /  k = {k}',fontsize=16)
        fig.supxlabel('Percentage points    |    dots: individual seeds    |    diamonds: means',fontsize=10)
        for ext in ['png','pdf']:
            fig.savefig(root/'analysis'/f'delta_k{k}.{ext}',dpi=225)
        plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    figures(parser.parse_args().smoke)
