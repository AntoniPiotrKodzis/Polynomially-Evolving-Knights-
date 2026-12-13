import numpy as np
from numba import njit
@njit
def spiral(W):
 M=W*W;sp=np.empty(M,np.int32);rk=np.empty(M,np.int32);x=y=W//2;n=0;d=0;l=1;dx=(1,0,-1,0);dy=(0,1,0,-1)
 sp[n]=y*W+x;rk[sp[n]]=n;n+=1
 while n<M:
  for k in range(2):
   for j in range(l):
    x+=dx[d];y+=dy[d]
    if 0<=x<W and 0<=y<W and n<M:sp[n]=y*W+x;rk[sp[n]]=n;n+=1
   d=(d+1)%4
  l+=1
 return sp,rk
@njit
def moves(v,k,W):
 arr=np.empty(8,np.int32);n=0
 if k>=W or k<1:return arr[:0]
 x=v%W;y=v//W
 for a in (-1,1):
  for b in (-1,1):
   xx=x+a;yy=y+b*k
   if 0<=xx<W and 0<=yy<W:arr[n]=yy*W+xx;n+=1
   if k!=1:
    xx=x+a*k;yy=y+b
    if 0<=xx<W and 0<=yy<W:arr[n]=yy*W+xx;n+=1
 return arr[:n]
@njit
def run(W,sp,rk,p,limit):
 M=W*W;occ=np.zeros(M,np.uint8);att=np.zeros((2,M),np.int32);out=np.zeros((2,M),np.int32);pos=np.empty((2,limit//2+1),np.int32);ns=np.zeros(2,np.int32);first=np.zeros(2,np.int32);hist=np.empty(limit,np.int32)
 for t in range(limit):
  c=t%2;o=1-c;n=ns[c];r=first[c]
  # update existing movers first; their own attack field does not restrict new same color
  if p[c,0]!=p[c,-1] or p[c,0]!=p[c,1]:
   for age in range(n):
    k0=p[c,age];k1=p[c,age+1]
    if k0==k1:continue
    z=pos[c,n-1-age]
    for u in moves(z,k1,W):
     if occ[u]==o+1:return t,1,hist[:t],occ
    for u in moves(z,k0,W):
     att[c,u]-=1
     if rk[u]<first[o] and occ[u]==0 and att[c,u]==0 and out[o,u]==0:first[o]=rk[u]
    for u in moves(z,k1,W):att[c,u]+=1
  while r<M:
   v=sp[r]
   if occ[v]==0 and att[o,v]==0 and out[c,v]==0:break
   r+=1
  if r==M:return t,2,hist[:t],occ
  first[c]=r;v=sp[r];occ[v]=c+1;pos[c,n]=v;ns[c]+=1;hist[t]=r
  for u in moves(v,p[c,0],W):att[c,u]+=1
  for u in moves(v,p[o,0],W):out[o,u]+=1
 return limit,0,hist,occ
if __name__=='__main__':
 W=151;limit=600;sp,rk=spiral(W);x=np.arange(limit//2+2,dtype=np.int64)
 # search same and mixed: p0 1..8, slopes 0..8, quadratic 0..3, including delayed-change polynomials
 polys=[]
 for b in range(1,9):
  for a in range(9):
   for q in range(4):
    vals=b+a*x+q*x*x
    if a==q==0 or a+q>0:polys.append(((b,a,q),np.minimum(W,vals).astype(np.int32)))
 for b in range(1,9):
  for a in range(1,5):
   polys.append(((b,-a,a),np.minimum(W,b+a*x*(x-1)).astype(np.int32)))
 best=[];total=0
 for i,(a,p) in enumerate(polys):
  for j,(b,q) in enumerate(polys):
   if (a[1:]==(0,0) and b[1:]==(0,0)) or (np.all(p[:8]%2==1) and np.all(q[:8]%2==1)):continue
   t,s,h,o=run(W,sp,rk,np.stack((p,q)),limit);total+=1
   if t>=100:
    best.append((t,a,b,int(h.max()),s));
  if i%50==0:print('progress',i,len(best),flush=True)
 print('total',total,'survivors',len(best),flush=True)
 best.sort(reverse=True)
 for v in best[:100]:print(v,flush=True)
 np.save('knight_search_results.npy',np.array(best,dtype=object),allow_pickle=True)
