"""Mean and Gaussian smoothing — CM3 Numerical Image Processing.
Adjust white-noise standard deviation, box width, and Gaussian scale. Compare image quality and the intensity profile.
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

def demo(noise=0.10, k=7, sigma=1.5):
    A=camera(); B=A+noise*np.random.default_rng(42).standard_normal(A.shape)
    box=ndi.uniform_filter(B,k,mode='reflect'); gauss=ndi.gaussian_filter(B,sigma,mode='reflect')
    fig,axs=plt.subplots(2,3,figsize=(9,5.1),gridspec_kw={'height_ratios':[1,0.65]})
    for ax,z,t in zip(axs[0],[B,box,gauss],[f'Noisy: {psnr(A,B):.1f} dB',f'Mean: {psnr(A,box):.1f} dB',f'Gaussian: {psnr(A,gauss):.1f} dB']):
        ax.imshow(z,cmap='gray',vmin=0,vmax=1); ax.set_title(t); ax.axis('off')
    for ax,z,t in zip(axs[1],[B,box,gauss],['Noisy row','Mean row','Gaussian row']):
        ax.plot(A[70],color=NAVY,ls='--',lw=1,label='Reference'); ax.plot(z[70],color=TEAL,lw=1.2); ax.set_ylim(-.3,1.3); ax.set_title(t,fontsize=10); ax.set_xlabel('Column'); ax.grid(alpha=.15)
    fig.tight_layout(); return fig

if __name__ == "__main__":
    demo()
    plt.show()
