"""Bilateral filtering — CM3 Numerical Image Processing.
Vary spatial scale and intensity scale. A direct NumPy implementation calculates adaptive normalized weights; compare with Gaussian smoothing.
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

def bilateral(A,sigma_s,sigma_r):
    radius=int(np.ceil(2*sigma_s)); P=np.pad(A,radius,mode='symmetric'); num=np.zeros_like(A); den=np.zeros_like(A)
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            Q=P[radius+dy:radius+dy+A.shape[0],radius+dx:radius+dx+A.shape[1]]
            w=np.exp(-(dx*dx+dy*dy)/(2*sigma_s**2)-(Q-A)**2/(2*sigma_r**2))
            num+=w*Q; den+=w
    return num/den

def demo(noise=.08,sigma_s=2.,sigma_r=.12):
    A=camera(144); B=A+noise*np.random.default_rng(42).standard_normal(A.shape)
    G=ndi.gaussian_filter(B,sigma_s,mode='reflect'); C=bilateral(B,sigma_s,sigma_r)
    return images([A,B,G,C],['Reference','Noisy',f'Gaussian {psnr(A,G):.1f} dB',f'Bilateral {psnr(A,C):.1f} dB'])

if __name__ == "__main__":
    demo()
    plt.show()
