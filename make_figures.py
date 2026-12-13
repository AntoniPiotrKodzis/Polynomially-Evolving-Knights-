from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from PIL import Image
D=Path(__file__).parent/'data'; O=Path(__file__).parent/'figures'; O.mkdir(exist_ok=True)
colors=['#f5f4ee','#20242a','#c43d43','#5d85b3','#ae65aa','#e6a438']
# codes: empty, black, red, black excluded, red excluded, both excluded

def data(c):
 z=np.load(D/(c+'.npz')); occ=z['occupancy']; at=z['attacks']; rev=z['reverse_newborn']; a=(at[1]>0)|(rev[0]>0); b=(at[0]>0)|(rev[1]>0); v=np.where(a&b,5,np.where(a,3,np.where(b,4,0)));v[occ>0]=occ[occ>0];return z,v

def im(ax,v):
 ax.imshow(v,cmap=ListedColormap(colors),vmin=0,vmax=5,interpolation='nearest',origin='lower');ax.set_xticks([]);ax.set_yticks([])
 for sp in ax.spines.values(): sp.set_color('#aaa');sp.set_linewidth(.5)

fig,axs=plt.subplots(3,3,figsize=(7.1,5.55),layout='constrained')
for ax,c in zip(axs.flat,['LL','LQ','QL','CQ','QC','QQ','TT','EE','GG']):
 z,v=data(c);im(ax,v[484:515,484:515]); ax.set_title(f'{c[0]}/{c[1]}  |  {len(z["history"])} placements',fontsize=10)
fig.legend(handles=[Patch(facecolor=colors[i],label=s) for i,s in [(1,'Black'),(2,'Red'),(3,'Black excluded'),(4,'Red excluded'),(5,'Both excluded')]],loc='outside lower center',ncol=5,fontsize=8,frameon=False)
fig.savefig(O/'degenerate.png',dpi=200);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7.1,3.2),layout='constrained')
for ax,c in zip(axs,['OO','UV']):
 z,v=data(c); im(ax,v[484:515,484:515]); ax.set_title(f'{c[0]}/{c[1]}: central $31\\times31$ cells',fontsize=11)
fig.savefig(O/'parity.png',dpi=200);plt.close(fig)
z,v=data('CC'); palette=np.array([tuple(bytes.fromhex(c[1:])) for c in colors],dtype=np.uint8);Image.fromarray(palette[v[::-1]]).save(O/'classical.png')
fig,axs=plt.subplots(1,2,figsize=(7.1,2.85),layout='constrained')
for ax,c in zip(axs,['LQ','EE']):
 z,v=data(c); t=z['local_exclusion_toggles'][2,484:515,484:515]; h=ax.imshow(t,interpolation='nearest',vmin=0,vmax=6,cmap='viridis',origin='lower'); ax.set_title(f'{c[0]}/{c[1]}: joint-exclusion switches',fontsize=10);ax.set_xticks([]);ax.set_yticks([])
fig.colorbar(h,ax=axs,shrink=.83,ticks=range(7),label='Switch count');fig.savefig(O/'switches.png',dpi=200);plt.close(fig)

from verify_knights import sim
fig,axs=plt.subplots(1,3,figsize=(7.1,2.1),layout='constrained')
for ax,coefs,n in zip(axs,[((8,),(1,6,1)),((1,5,2),(8,)),((8,8,3),(8,8,3))],[477,454,377]):
 t,h,conf,pos=sim(coefs); assert t==n
 a=np.zeros((31,31),dtype=np.uint8)
 for c in range(2):
  for x,y in pos[c]:a[y+15,x+15]=c+1
 im(ax,a);ax.set_title(f'{n} successful insertions',fontsize=10)
 if conf:
  (x,y),(u,v),_,_=conf;ax.plot([x+15,u+15],[y+15,v+15],color='#e6a438',linewidth=1.5);ax.scatter([x+15,u+15],[y+15,v+15],s=20,facecolors='none',edgecolors='#e6a438',linewidths=1.0)
fig.savefig(O/'extended.png',dpi=200);plt.close(fig)
