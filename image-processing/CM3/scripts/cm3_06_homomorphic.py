"""Homomorphic filtering — CM3 Numerical Image Processing.
Generate positive multiplicative lognormal noise, filter in the log domain, and exponentiate. Compare against filtering directly in intensity space.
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

def demo(noise=.35,sigma=1.2):
    A=.08+.84*camera(); Z=np.random.default_rng(42).standard_normal(A.shape)
    # Median-one lognormal noise: log(n) is zero-mean Gaussian.
    B=A*np.exp(noise*Z); linear=ndi.gaussian_filter(B,sigma); log_est=np.exp(ndi.gaussian_filter(np.log(B),sigma))
    return images([A,B,linear,log_est],['Positive reference','Multiplicative noise',f'Linear {psnr(A,linear):.1f} dB',f'Log-domain {psnr(A,log_est):.1f} dB'])

if __name__ == "__main__":
    demo()
    plt.show()
