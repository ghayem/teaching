from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage import data,transform
from matplotlib.patches import Rectangle
from PIL import Image
A=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'assets'; A.mkdir(exist_ok=True,parents=True)
N='#172B4D'; T='#007F86'; O='#C67834'; G='#748495'
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','text.color':N,'axes.labelcolor':N,'figure.facecolor':'white'})
def save(fig,n):
    fig.tight_layout(pad=.7); fig.savefig(A/(n+'.png'),dpi=200,bbox_inches='tight',pad_inches=.10);plt.close(fig)
def panels(z,labels,n,lims=None,cmaps=None):
    fig,ax=plt.subplots(1,len(z),figsize=(3*len(z),3.1),squeeze=False)
    for i,(a,b,t) in enumerate(zip(ax[0],z,labels)):
        l,h=(0,1) if lims is None else lims[i];a.imshow(b,cmap='gray' if cmaps is None else cmaps[i],vmin=l,vmax=h);a.set_title(t,fontsize=12);a.axis('off')
    save(fig,n)
x=transform.resize(data.camera(),(192,192),anti_aliasing=True);rng=np.random.default_rng(42);b=x+.09*rng.standard_normal(x.shape)
panels([x,b,ndi.gaussian_filter(b,1.2),np.hypot(ndi.sobel(x,0),ndi.sobel(x,1))/8],['Input','Additive noise','Smoothed','Gradient magnitude'],'hero',[(0,1),(0,1),(0,1),(0,.35)])
# boundary examples on constant bright patch
im=np.ones((35,35))*.8; im[10:25,10:25]=.2
panels([im]+[ndi.uniform_filter(im,9,mode=m) for m in ['constant','nearest','wrap']],['Input','Zero extension','Replicate','Periodic'],'padding')
# convolution animation: fixed grid and kernel output
A0=np.arange(25).reshape(5,5)%7; K=np.array([[0,0,1],[0,2,0],[3,0,0]])/6; P=np.pad(A0,1,mode='constant'); out=np.zeros_like(A0,float); frames=[]
for i in range(5):
 for j in range(5):
    out[i,j]=(P[i:i+3,j:j+3]*K[::-1,::-1]).sum(); fig,axs=plt.subplots(1,3,figsize=(7.8,2.7))
    for ax,z,t in zip(axs,[P,K[::-1,::-1],out],['Zero-padded input','Flipped kernel',f'Output [{i},{j}]']):
        ax.imshow(z,cmap='Blues',vmin=0,vmax=max(z.max(),1));ax.set_title(t,fontsize=11);ax.set_xticks([]);ax.set_yticks([])
        for (r,c),v in np.ndenumerate(z):ax.text(c,r,f'{v:.1g}',ha='center',va='center',color='white' if v>.65*max(z.max(),1) else N,fontsize=8)
    axs[0].add_patch(Rectangle((j-.5,i-.5),3,3,fill=False,edgecolor=O,lw=2.5));axs[2].add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,edgecolor=O,lw=2.5));fig.tight_layout();fig.canvas.draw();frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[...,:3].copy()));plt.close(fig)
frames[0].save(A/'convolution.gif',save_all=True,append_images=frames[1:],duration=450,loop=0,disposal=2)
# Gaussian & uniform weights and variance curve
fig,ax=plt.subplots(1,2,figsize=(8,3.2));u=np.arange(-8,9);v=np.exp(-u*u/(2*2**2));v/=v.sum();w=(abs(u)<=3)/7
ax[0].plot(u,w,'o-',c=O,label='7-point mean');ax[0].plot(u,v,'o-',c=T,label='Gaussian, σ=2');ax[0].set(xlabel='Offset',ylabel='Normalized weight');ax[0].legend(frameon=False,fontsize=10)
k=np.arange(1,20,2);ax[1].plot(k,1/k**2,'o-',c=T);ax[1].set(xlabel='Box width k',ylabel='Output noise variance / input',yscale='log');ax[1].grid(alpha=.2);save(fig,'weights')
# Step derivatives with correct centered laplacian
u=np.arange(-9,10);v=(u>=0).astype(float);f=np.r_[np.diff(v),0];c=(np.roll(v,-1)-np.roll(v,1))/2;c[[0,-1]]=0;l=np.roll(v,-1)+np.roll(v,1)-2*v;l[[0,-1]]=0
fig,axs=plt.subplots(1,3,figsize=(9,2.8));axs[0].step(u,v,where='mid',color=N,lw=2);axs[0].set_title('Intensity step');axs[1].plot(u,f,'o-',c=O,label='Forward');axs[1].plot(u,c,'s-',c=T,label='Centered');axs[1].legend(frameon=False,fontsize=10);axs[1].set_title('First differences');axs[2].stem(u,l,linefmt=O,markerfmt='o',basefmt=' ');axs[2].set_title('Second difference');
for ax in axs: ax.set_xlabel('Pixel index');ax.grid(alpha=.15)
save(fig,'step')
L=ndi.laplace(x);sharp=x-.65*L
panels([x,L,sharp],['Input','Signed Laplacian','Sharpened'], 'sharpen',[(0,1),(-.5,.5),(0,1)],['gray','RdBu_r','gray'])
# Kirsch masks for 8 compass orientations, response max over correlations
per=[(0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0)]; masks=[]
for r in range(8):
    K=np.full((3,3),-3.);K[1,1]=0
    for s in range(3):K[per[(r+s)%8]]=5
    masks.append(K)
R=np.stack([ndi.correlate(x,K,mode='reflect') for K in masks]);mag=R.max(0);direction=R.argmax(0)
panels([x,mag,direction],['Input','Maximum response','Best compass mask'], 'kirsch',[(0,1),(0,8),(0,7)],['gray','gray','twilight'])
# sort example with outlier
fig,ax=plt.subplots(figsize=(6,2.5));vals=np.array([.18,.19,.2,.2,.22,.24,.25,.26,1]);ax.bar(np.arange(1,10),vals,color=[G]*4+[T]+[G]*3+[O]);ax.axhline(vals.mean(),color=O,ls='--',label=f'Mean = {vals.mean():.2f}');ax.axhline(np.median(vals),color=T,ls='--',label=f'Median = {np.median(vals):.2f}');ax.set(xlabel='Rank after sorting',ylabel='Intensity',ylim=(0,1.1));ax.set_xticks(range(1,10));ax.legend(frameon=False);save(fig,'rank')
# bilateral weights for step neighborhood
u=np.arange(-12,13);v=np.where(u<2,.2,.8);w=np.exp(-u*u/(2*5**2));r=np.exp(-(v-v[12])**2/(2*.15**2));c=w*r;c/=c.sum();fig,axs=plt.subplots(2,1,figsize=(7.3,3.6),sharex=True);axs[0].step(u,v,where='mid',color=N,lw=2);axs[0].axvline(0,color=O,ls='--');axs[0].set_ylabel('Intensity');axs[0].set_title('Center at a pixel near an edge');axs[1].plot(u,w/w.sum(),c=O,label='Spatial only');axs[1].plot(u,c,c=T,label='Bilateral');axs[1].set(xlabel='Pixel offset',ylabel='Normalized weight');axs[1].legend(frameon=False,fontsize=10);save(fig,'bilateral_weights')
# add demo for choosing noise and edge-preserving approaches
