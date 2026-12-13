import numpy as np, pandas as pd, zipfile
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from simulate import POLYS,CASES,W,M
p=Path(__file__).parent
sp=np.load(p/'spiral.npy');df=pd.read_csv(p/'summary.csv');out=[]
colors=np.array([[248,247,241],[25,28,34],[196,53,62],[229,165,57],[95,135,180],[173,102,174]],np.uint8)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
mont=Image.new('RGB',(960,5*268),(255,255,255));d=ImageDraw.Draw(mont)
for i,c in enumerate(CASES):
 z=np.load(p/(c+'.npz'));occ=z['occupancy'];att=z['attacks'];rev=z['reverse_newborn'];tog=z['local_exclusion_toggles'];hist=z['history'];
 # independently reconstruct final attack map using chronological history, vectorized by age
 check=np.zeros((2,M),np.int32)
 for j,pol in enumerate(c):
  cells=sp[hist[j::2]];ages=np.arange(len(cells)-1,-1,-1,dtype=np.int64)
  coeff=POLYS[pol];k=np.full(len(cells),coeff[0],np.int64)
  if len(coeff)>1:
   # only ages <= 1000 can be relevant for these monotone polynomials; avoid overflow
   a=np.minimum(ages,1000);k=sum(v*a**h for h,v in enumerate(coeff));k=np.minimum(k,1000)
  x=cells%W;y=cells//W; mask=k<W;x=x[mask];y=y[mask];k=k[mask]
  for a in [-1,1]:
   for b in [-1,1]:
    for dx,dy in [(a+0*k,b*k),(a*k,b+0*k)]:
     xx=x+dx;yy=y+dy;m=(xx>=0)&(xx<W)&(yy>=0)&(yy<W);np.add.at(check[j],yy[m]*W+xx[m],1)
 assert np.array_equal(check.reshape(att.shape),att),c
 bb=(att[1]>0)|(rev[0]>0);rr=(att[0]>0)|(rev[1]>0);both=bb&rr&(occ==0);actual=(att[0]>0)&(att[1]>0)&(occ==0);permanent=(rev[0]>0)&(rev[1]>0)&(occ==0)
 out.append(dict(case=c,local_both_final=both.sum(),permanent_newborn_exclusion=permanent.sum(),local_both_ever=(tog[2]>0).sum(),local_both_reopened=(tog[2]>=2).sum(),local_both_reexcluded=(tog[2]>=3).sum(),local_black_reexcluded=(tog[0]>=3).sum(),local_red_reexcluded=(tog[1]>=3).sum(),max_local_joint_toggles=tog[2].max()))
 # board map (gold = excluded from both locally; blue/purple single-colour excluded)
 a=np.zeros_like(occ);a[bb&~rr]=4;a[rr&~bb]=5;a[both]=3;a[occ>0]=occ[occ>0]
 img=Image.fromarray(colors[a][::-1]);img.save(p/(c+'_board.png'))
 # separate joint-admissibility changes map: 0 white, 1 pale, >=2 darker, >=3 purple
 palette=np.array([[248,247,241],[244,204,117],[222,126,69],[124,66,139]],np.uint8)
 Image.fromarray(palette[np.minimum(tog[2],3)][::-1]).save(p/(c+'_changes.png'))
 col=i%3;row=i//3;x=col*320;y=row*268
 d.text((x+10,y+6),f'{c[0]} / {c[1]}   |   {len(hist):,} knights',fill=(30,30,30),font=font)
 if len(hist)<100:
  # show 31x31 central crop including attack fields and visible conflict
  view=img.crop((485,485,516,516)).resize((217,217),Image.Resampling.NEAREST)
  caption='Central 31 × 31 cells'
 else:
  view=img.resize((217,217),Image.Resampling.NEAREST);caption='Full 1,000 × 1,000 board'
 mont.paste(view,(x+50,y+30));d.text((x+50,y+248),caption,fill=(60,60,60),font=small)
mont.save(p/'overview.png')
df=df.merge(pd.DataFrame(out),on='case');df.to_csv(p/'results.csv',index=False)
print(df[['case','local_both_final','permanent_newborn_exclusion','local_both_reopened','local_both_reexcluded','local_black_reexcluded','local_red_reexcluded','max_local_joint_toggles']].to_string(index=False))
print('first CC:',np.load(p/'CC.npz')['history'][:20]);print('LQ:',np.load(p/'LQ.npz')['history'])
with zipfile.ZipFile('/mnt/data/polynomial_knights_simulations.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in p.iterdir():
  if f.suffix in ('.npz','.npy','.png','.csv','.py') and f.is_file():z.write(f,f.name)
