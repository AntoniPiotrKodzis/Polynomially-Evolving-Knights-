from itertools import product

def spiral():
 x=y=0;yield(x,y);d=0;l=1;ds=((1,0),(0,1),(-1,0),(0,-1))
 while True:
  for _ in range(2):
   dx,dy=ds[d%4]
   for _ in range(l):
    x+=dx;y+=dy;yield x,y
   d+=1
  l+=1

def move(v,k):
 x,y=v
 return {(x+a*u,y+b*w) for u,w in [(1,k),(k,1)] for a,b in product((-1,1),repeat=2)}
def sim(coefs,limit=600):
 P=lambda c,n:sum(k*n**i for i,k in enumerate(coefs[c]))
 pos=[[],[]];occ=set();hist=[];cells=[];sp=spiral()
 for t in range(limit):
  c=t%2;o=1-c;n=len(pos[c]);opp=set(pos[o]);my=set(pos[c]);bad=set()
  for i,v in enumerate(pos[c]):
   k=P(c,n-i);a=move(v,k)&opp
   if a:return len(hist),hist,(v,sorted(a)[0],k,n-i),pos
  for i,v in enumerate(pos[o]):bad.update(move(v,P(o,len(pos[o])-1-i)));bad.update(move(v,P(c,0)))
  while len(cells)<=t+16*len(opp):cells.append(next(sp))
  for j,v in enumerate(cells):
   if v not in occ and v not in bad:break
  else:raise Exception('no square')
  occ.add(v);pos[c].append(v);hist.append(j)
 return len(hist),hist,None,pos
if __name__=='__main__':
 for coefs in [((8,0,0),(1,6,1)),((8,8,3),(8,8,3)),((2,8,3),(2,0,0)),((2,8,3),(2,8,3)),((2,1,0),(2,0,1)),((2,0,0),(2,0,0))]:
  t,h,b,p=sim(coefs); print(coefs,t,max(h),b,'first20',h[:20]);
