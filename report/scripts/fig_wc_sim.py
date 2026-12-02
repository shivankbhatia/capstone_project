# Plots the 50-seed word-completion simulation from prototype/demo_data/word_completion_sanity.json
import json, sys, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np
d=json.load(open(sys.argv[1]))
P=d['presets']; names=list(P.keys())
names.sort(key=lambda n:-P[n]['lm_wc']['keystroke_savings']['mean'])
arms=[('eeg_only','EEG only','#9aa5a0'),('lm','LM letters ($\\alpha$=0.1)','#5b8f74'),('lm_wc','LM + word suggestions','#1f5c3f')]
fig,ax=plt.subplots(1,2,figsize=(11,4.2),gridspec_kw={'width_ratios':[3,1.1]})
x=np.arange(len(names)); w=0.27
for i,(k,lab,c) in enumerate(arms):
    m=[P[n][k]['chars_per_min']['mean'] for n in names]
    ax[0].bar(x+(i-1)*w,m,w,label=lab,color=c)
ax[0].set_xticks(x); ax[0].set_xticklabels([n.title() for n in names],rotation=35,ha='right',fontsize=8)
ax[0].set_ylabel('Characters per minute (mean of 50 seeds)'); ax[0].legend(fontsize=8,frameon=False)
ax[0].set_title('(a) Typing rate per preset',fontsize=10,loc='left')
pm=d['pooled_mean_of_preset_means']
ks=[100*P[n]['lm_wc']['keystroke_savings']['mean'] for n in names]
ax[1].barh(np.arange(len(names)),ks,color='#1f5c3f'); ax[1].set_yticks(np.arange(len(names))); ax[1].set_yticklabels([n.title() for n in names],fontsize=8)
ax[1].invert_yaxis(); ax[1].set_xlabel('Keystroke savings (%)'); ax[1].axvline(100*pm['lm_wc']['keystroke_savings'],ls='--',c='k',lw=.8)
ax[1].set_title('(b) Savings, LM + words',fontsize=10,loc='left')
for a in ax: a.spines[['top','right']].set_visible(False)
plt.tight_layout(); plt.savefig(sys.argv[2])
