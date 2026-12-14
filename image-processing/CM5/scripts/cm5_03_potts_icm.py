"""CM5: original implementation of checkerboard ICM for a Gaussian/Potts model."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.ndimage import convolve
from matplotlib.colors import ListedColormap

Y,X = np.mgrid[:96,:96]
truth = np.zeros(X.shape,dtype=int)
truth[(X-33)**2/23**2+(Y-46)**2/30**2<1]=1
truth[(X-68)**2/16**2+(Y-60)**2/17**2<1]=2
mu=np.array([.22,.48,.75]);sigma=.13
A=mu[truth]+sigma*np.random.default_rng(42).standard_normal(truth.shape)
data=(A[...,None]-mu)**2/(2*sigma**2)
initial=np.argmin(data,axis=-1)
K=np.array([[0,1,0],[1,0,1],[0,1,0]])

def icm(beta,sweeps):
    labels=initial.copy()
    for _ in range(sweeps):
        for parity in [0,1]:
            # Count disagreements with the 4-neighbors; outside pixels do not count.
            cost=np.stack([data[...,k]+beta*convolve((labels!=k).astype(float),K,mode='constant',cval=0) for k in range(len(mu))],axis=-1)
            mask=(X+Y)%2==parity
            labels[mask]=np.argmin(cost,axis=-1)[mask]
    return labels

def energy(z,beta):
    return np.take_along_axis(data,z[...,None],axis=-1).sum()+beta*(np.count_nonzero(z[1:]!=z[:-1])+np.count_nonzero(z[:,1:]!=z[:,:-1]))
fig,ax=plt.subplots(1,3,figsize=(11,4.7));plt.subplots_adjust(bottom=.22)
beta=Slider(fig.add_axes([.24,.11,.62,.03]),'Potts β',0,4,valinit=1.3)
sweeps=Slider(fig.add_axes([.24,.05,.62,.03]),'ICM sweeps',0,20,valinit=8,valstep=1)
cmap=ListedColormap(['#223A59','#33A6A1','#F5B15C'])
def update(_=None):
    z=icm(beta.val,int(sweeps.val))
    for p,a,t,c,hi in zip(ax,[A,z,truth],['Observation',f'ICM | accuracy {(z==truth).mean():.1%}','Reference labels'],['gray',cmap,cmap],[1,2,2]):
        p.clear();p.imshow(a,cmap=c,vmin=0,vmax=hi);p.set_title(t);p.axis('off')
    fig.suptitle(f'Energy = {energy(z,beta.val):.0f} (compare only at fixed β)');fig.canvas.draw_idle()
beta.on_changed(update);sweeps.on_changed(update);update();plt.show()
