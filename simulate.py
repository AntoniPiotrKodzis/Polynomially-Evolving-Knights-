import numpy as np
from numba import njit
from pathlib import Path
import csv
W=1000; M=W*W
ROOT=Path(__file__).parent
@njit
def spiral():
    sp=np.empty(M,np.int32); ranks=np.empty(M,np.int32)
    x=y=499; n=0; d=0; l=1
    sp[n]=y*W+x; ranks[sp[n]]=n; n+=1
    dx=(1,0,-1,0);dy=(0,1,0,-1)
    while n<M:
        for k in range(2):
            for j in range(l):
                x+=dx[d];y+=dy[d]
                if 0<=x<W and 0<=y<W and n<M:
                    sp[n]=y*W+x;ranks[sp[n]]=n;n+=1
            d=(d+1)%4
        l+=1
    return sp,ranks
@njit
def moves(v,k):
    arr=np.empty(8,np.int32);n=0
    if k>=W:return arr[:0]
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
def run(sp,ranks,p):
    occ=np.zeros(M,np.uint8);birth=np.zeros(M,np.int32);att=np.zeros((2,M),np.int32);out=np.zeros((2,M),np.int32)
    togg=np.zeros((2,M),np.int32);joint=np.zeros(M,np.int32);old=np.zeros(M,np.uint8);mark=np.zeros(M,np.uint8)
    local=np.zeros(M,np.uint8); localtog=np.zeros((3,M),np.int32); touched=np.empty(M,np.int32);pos=np.empty((2,M//2),np.int32);ns=np.zeros(2,np.int32);first=np.zeros(2,np.int32)
    history=np.empty(M,np.int32);t=0;stop=0;src=-1;dst=-1;disp=-1
    while t<M:
        c=t%2;o=1-c;n=ns[c];nc=0
        dynamic=p[c,0]!=p[c,1]
        active=0
        if dynamic:
            while active<n and p[c,active]<W:active+=1
            for age in range(active):
                v=pos[c,n-1-age];k=p[c,age+1]
                for u in moves(v,k):
                    if occ[u]==o+1:src=v;dst=u;disp=k;break
                if src>=0:break
            if src>=0:stop=1;break
        r=first[c]
        while r<M:
            v=sp[r]
            if occ[v]==0 and att[o,v]==0 and out[c,v]==0:break
            r+=1
        first[c]=r
        if r==M:stop=2;break
        v=sp[r]
        if dynamic:
            for age in range(active):
                z=pos[c,n-1-age];k0=p[c,age];k1=p[c,age+1]
                if k0==k1:continue
                for d in range(2):
                    k=k0 if d==0 else k1;delta=-1 if d==0 else 1
                    for u in moves(z,k):
                        if mark[u]==0:
                            mark[u]=1;touched[nc]=u;nc+=1;old[u]=(att[0,u]>0)+2*(att[1,u]>0)
                        att[c,u]+=delta
        occ[v]=c+1;birth[v]=t+1;pos[c,n]=v;ns[c]+=1;history[t]=r;t+=1
        for u in moves(v,p[c,0]):
            if mark[u]==0:mark[u]=1;touched[nc]=u;nc+=1;old[u]=(att[0,u]>0)+2*(att[1,u]>0)
            att[c,u]+=1
        for u in moves(v,p[o,0]):
            if mark[u]==0:mark[u]=1;touched[nc]=u;nc+=1;old[u]=(att[0,u]>0)+2*(att[1,u]>0)
            out[o,u]+=1
        for j in range(nc):
            u=touched[j];s=(att[0,u]>0)+2*(att[1,u]>0);prev=old[u]
            if (s^prev)&1:togg[0,u]+=1
            if (s^prev)&2:togg[1,u]+=1
            if (s==3)!=(prev==3):joint[u]+=1
            if occ[u]==0:
                q=(att[1,u]>0 or out[0,u]>0)+2*(att[0,u]>0 or out[1,u]>0)
                for a in range(2):
                    if (q^local[u])&(1<<a):localtog[a,u]+=1
                if (q==3)!=(local[u]==3):localtog[2,u]+=1
                local[u]=q
            for a in range(2):
                if ranks[u]<first[a] and occ[u]==0 and att[1-a,u]==0 and out[a,u]==0:first[a]=ranks[u]
            mark[u]=0
    return occ,birth,att,out,togg,joint,localtog,history[:t],stop,src,dst,disp
POLYS={'C':(2,), 'L':(2,1),'Q':(2,0,1),'T':(2,0,0,1),'E':(2,2),'G':(2,0,0,0,1),'F':(2,1000),'O':(3,1000),'U':(3,0,0,0,2),'V':(3,0,0,0,0,2)}
CASES=['CC','LL','LQ','QL','CQ','QC','QQ','TT','EE','GG','FF','CF','FC','OO','UV']
def main():
    sp,ranks=spiral()
    assert len(np.unique(sp))==M
    np.save(ROOT/'spiral.npy',sp)
    with open(ROOT/'summary.csv','w') as f:
        writer=csv.writer(f);writer.writerow(['case','turns','black','red','stop','src','dst','displacement','final_conflicts','both_attacked_empty','ever_both_attacked','both_released','both_repeated','black_repeated','red_repeated','max_joint_toggles','max_spiral','mixed_edges','occupied_edges'])
        for case in CASES:
            p=np.array([[min(W,sum(a*x**i for i,a in enumerate(POLYS[c]))) for x in range(W+2)] for c in case],dtype=np.int32)
            occ,birth,att,out,togg,joint,localtog,hist,stop,src,dst,disp=run(sp,ranks,p)
            assert np.all(att>=0)
            conf=att[1,occ==1].sum()+att[0,occ==2].sum();assert conf==0
            np.savez_compressed(ROOT/(case+'.npz'),occupancy=occ.reshape(W,W),birth=birth.reshape(W,W),attacks=att.reshape(2,W,W),reverse_newborn=out.reshape(2,W,W),attack_toggles=togg.reshape(2,W,W),joint_toggles=joint.reshape(W,W),local_exclusion_toggles=localtog.reshape(3,W,W),history=hist,conflict=np.array([src,dst,disp]),stop=stop)
            z=occ.reshape(W,W);mix=edges=0
            for a,b in [(z[1:],z[:-1]),(z[:,1:],z[:,:-1])]:
                both=(a>0)&(b>0);edges+=both.sum();mix+=(both&(a!=b)).sum()
            row=[case,len(hist),(occ==1).sum(),(occ==2).sum(),['full','old_pair_conflict','no_legal_cell'][stop],src,dst,disp,conf,((occ==0)&(att[0]>0)&(att[1]>0)).sum(),(joint>0).sum(),(joint>=2).sum(),(joint>=3).sum(),(togg[0]>=3).sum(),(togg[1]>=3).sum(),joint.max(),hist.max(),mix,edges]
            writer.writerow(row);f.flush();print(row,flush=True)
if __name__=='__main__':main()
