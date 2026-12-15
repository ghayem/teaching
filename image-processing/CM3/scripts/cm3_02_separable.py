"""Separable filters — CM3 Numerical Image Processing.
Verify the outer product and compare a single 2D filtering operation with two 1D passes. Change the kernel width.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy import signal
from skimage import data, transform, restoration
from time import perf_counter

NAVY='#172B4D'; TEAL='#007F86'; ORANGE='#C67834'; GRAY='#748495'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','text.color':NAVY,'axes.labelcolor':NAVY,'figure.facecolor':'white'})

def camera(n=192):
    return transform.resize(data.camera(), (n,n), anti_aliasing=True)

def psnr(x,z):
    mse=np.mean((x-z)**2)
    return -10*np.log10(max(mse,1e-16))

def images(arrays, titles, limits=None, cmaps=None):
    fig,axs=plt.subplots(1,len(arrays),figsize=(3.0*len(arrays),3.1),squeeze=False)
    for i,ax in enumerate(axs[0]):
        lo,hi=(0,1) if limits is None else limits[i]
        ax.imshow(arrays[i],cmap='gray' if cmaps is None else cmaps[i],vmin=lo,vmax=hi)
        ax.set_title(titles[i],fontsize=11); ax.axis('off')
    fig.tight_layout(pad=.5)
    return fig

def demo(k=9):
    A=camera(256); v=np.ones(k)/k; K=np.outer(v,v)
    t=perf_counter(); direct=ndi.convolve(A,K,mode='reflect'); t1=perf_counter()-t
    t=perf_counter(); horiz=ndi.convolve1d(A,v,axis=1,mode='reflect'); two=ndi.convolve1d(horiz,v,axis=0,mode='reflect'); t2=perf_counter()-t
    assert np.allclose(direct,two)
    fig=images([A,horiz,two,np.abs(direct-two)],['Input','Horizontal pass','Vertical pass',f'Error max {np.max(abs(direct-two)):.1e}'],[(0,1)]*3+[(0,1e-14)])
    fig.subplots_adjust(top=.81)
    fig.suptitle(f'{k}×{k}: {k*k} taps vs {2*k} taps per pixel | measured: {1000*t1:.2f} vs {1000*t2:.2f} ms',y=.99,fontsize=11)
    return fig

if __name__ == "__main__":
    demo()
    plt.show()
