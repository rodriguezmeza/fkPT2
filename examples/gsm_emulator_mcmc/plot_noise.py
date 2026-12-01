#!/usr/bin/env python3
"""Plot old/new sampler differences beside paired likelihood-reweighting effects."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--short',type=Path,required=True);p.add_argument('--long',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--block',type=int,default=512)
    p.add_argument('--short-label',default='Original chains');p.add_argument('--long-label',default='Long independent chains')
    a=p.parse_args();short=json.loads(a.short.read_text());long=json.loads(a.long.read_text())
    names=list(long['parameters']);y=np.arange(len(names));block=str(a.block)
    labels={'class.h':r'$h$','class.omega_b':r'$\omega_b$','class.omega_cdm':r'$\omega_{\rm cdm}$',
            'class.A_s':r'$A_s$','clpt_b1':r'$b_1$','clpt_b2':r'$b_2$','s2eft':r'$\sigma^2_{\rm EFT}$'}
    fig,ax=plt.subplots(figsize=(9,5.5),constrained_layout=True)
    for data,offset,color,label in [(short,-.18,'#235a81',a.short_label),(long,0.,'#d77b21',a.long_label)]:
        x=[data['parameters'][n]['observed_median_shift_sigma'] for n in names]
        error=[2*data['bootstrap'][block]['parameters'][n]['observed_median_mcse_sigma'] for n in names]
        ax.errorbar(x,y+offset,xerr=error,fmt='o',capsize=3,color=color,label=label)
    x=[long['parameters'][n]['reweighted_median_shift_sigma'] for n in names]
    error=[2*long['bootstrap'][block]['parameters'][n]['paired_target_median_mcse_sigma'] for n in names]
    ax.errorbar(x,y+.18,xerr=error,fmt='D',capsize=3,color='#278349',label='Paired likelihood-reweighting effect')
    ax.axvline(0,color='#333333',lw=1)
    for boundary in [-.1,.1]:ax.axvline(boundary,color='#888888',ls=':',lw=1)
    ax.set(yticks=y,yticklabels=[labels.get(n,n) for n in names],
           xlabel=r'Median shift / direct posterior standard deviation (for each run)',
           title='CMASS: finite-chain differences and emulator posterior effects')
    ax.invert_yaxis();ax.legend(frameon=False,loc='best',fontsize=9)
    fig.text(.5,-.015,f'Error bars: ±2 circular-block bootstrap standard errors; block length {a.block}.',
             ha='center',fontsize=9)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=180,bbox_inches='tight');plt.close(fig)
    print(f'Saved {a.output}')


if __name__=='__main__':main()
