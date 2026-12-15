"""2D convolution and boundaries — CM3 Numerical Image Processing.
Move the output pixel; choose an extension rule and compare convolution with correlation. The asymmetric kernel makes the flip visible.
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

def demo(row=2, col=2, boundary='reflect', operation='convolution'):
    A=np.array([[0,1,2,3,4],[1,2,3,4,5],[2,3,4,5,6],[3,4,5,6,7],[4,5,6,7,8]],float)
    K=np.array([[0,0,1],[0,2,0],[3,0,0]],float)/6
    # NumPy symmetric extension corresponds to scipy.ndimage mode='reflect'.
    mode={'zero':'constant','reflect':'symmetric','replicate':'edge','wrap':'wrap'}[boundary]
    P=np.pad(A,1,mode=mode)
    W=P[row:row+3,col:col+3]
    used=K[::-1,::-1] if operation=='convolution' else K
    out=np.sum(np.lib.stride_tricks.sliding_window_view(P,(3,3))*used,axis=(-2,-1))
    fig,axs=plt.subplots(1,4,figsize=(11,3.2))
    for ax,z,t in zip(axs,[P,W,used,out],['Padded input','Current patch','Applied weights',f'Output = {out[row,col]:.2f}']):
        ax.imshow(z,cmap='Blues'); ax.set_title(t); ax.set_xticks([]); ax.set_yticks([])
        for (i,j),v in np.ndenumerate(z): ax.text(j,i,f'{v:.2g}',ha='center',va='center',color='white' if v>z.min()+.65*(z.max()-z.min()) else NAVY,fontsize=9)
    from matplotlib.patches import Rectangle
    axs[0].add_patch(Rectangle((col-.5,row-.5),3,3,fill=False,edgecolor=ORANGE,lw=3))
    axs[3].add_patch(Rectangle((col-.5,row-.5),1,1,fill=False,edgecolor=ORANGE,lw=3))
    fig.tight_layout(); return fig

if __name__ == "__main__":
    demo()
    plt.show()
