"""CM7: implement steepest descent and linear CG on an SPD quadratic."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

Q=np.array([[7.,5.5],[5.5,7.]])
x0=np.array([2.5,-1.2]);c=np.zeros(2)

def steepest_descent(Q,c,x,n=20):
    path=[x.copy()]
    for _ in range(n):
        g=Q@x-c
        if np.linalg.norm(g)<1e-12:break
        x=x-(g@g)/(g@Q@g)*g;path.append(x.copy())
    return np.array(path)

def cg(Q,c,x,n=20):
    r=c-Q@x;p=r.copy();path=[x.copy()]
    for _ in range(n):
        rr=r@r
        if rr<1e-24:break
        a=rr/(p@Q@p);x=x+a*p;rnew=r-a*(Q@p)
        path.append(x.copy());p=rnew+(rnew@rnew)/rr*p;r=rnew
    return np.array(path)
G=steepest_descent(Q,c,x0);C=cg(Q,c,x0)
assert np.linalg.norm(C[-1])<1e-10
u,v=np.meshgrid(np.linspace(-3,3,250),np.linspace(-3,3,250));F=.5*(Q[0,0]*u*u+2*Q[0,1]*u*v+Q[1,1]*v*v)
fig,ax=plt.subplots(figsize=(7,7));plt.subplots_adjust(bottom=.18)
k=Slider(fig.add_axes([.22,.07,.63,.035]),'Iteration',0,len(G)-1,valinit=0,valstep=1)
def update(_=None):
    j=int(k.val);ax.clear();ax.contour(u,v,F,levels=[.1,.5,1,2,4,8,16,30],colors='.8')
    ax.plot(*G[:j+1].T,'o-',label='Steepest descent');ax.plot(*C[:j+1].T,'s-',label='CG');ax.scatter([0],[0],marker='*',s=90,c='black');ax.legend();ax.set_aspect('equal');ax.set_title(f'Iteration {j}');ax.set_xlim(-3,3);ax.set_ylim(-3,3);fig.canvas.draw_idle()
k.on_changed(update);update();plt.show()
