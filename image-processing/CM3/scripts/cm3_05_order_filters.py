"""Order statistics and impulse noise — CM3 Numerical Image Processing.
Compare mean, median, trimmed mean, and a rank filter on the same corrupted image. Rank 0 and rank 1 in the slider correspond to minimum and maximum.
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

def demo(impulse=.08,k=3, trim=.20, rank=.5):
    A=camera(160); U=np.random.default_rng(42).random(A.shape); B=A.copy(); B[U<impulse/2]=0; B[U>1-impulse/2]=1
    patches=np.lib.stride_tricks.sliding_window_view(np.pad(B,k//2,mode='symmetric'),(k,k)).reshape(*B.shape,k*k)
    ordered=np.sort(patches,axis=-1); n=k*k; q=min(int(trim*n),(n-1)//2)
    M=ordered.mean(-1); med=ordered[...,n//2]; T=ordered[...,q:n-q].mean(-1); R=ordered[...,int(round(rank*(n-1)))]
    return images([B,M,med,T,R],['Impulse noise',f'Mean {psnr(A,M):.1f} dB',f'Median {psnr(A,med):.1f} dB',f'Trimmed {psnr(A,T):.1f} dB',f'Rank {int(round(rank*(n-1)))+1}/{n}'])

if __name__ == "__main__":
    demo()
    plt.show()
