"""Gradient, directional masks and Laplacian — CM3 Numerical Image Processing.
Adjust noise, smoothing before differentiation, edge threshold, and the derivative operator. Compare signed components, magnitude, and thresholded edges.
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

def derivatives(A, operator):
    if operator=='Roberts':
        # Two diagonal differences on each 2x2 cell; response centered between pixels.
        d1=(A[1:,1:]-A[:-1,:-1])/np.sqrt(2); d2=(A[1:,:-1]-A[:-1,1:])/np.sqrt(2)
        gx=(d1-d2)/np.sqrt(2); gy=(d1+d2)/np.sqrt(2)
        return np.pad(gx,((0,1),(0,1)),mode='edge'), np.pad(gy,((0,1),(0,1)),mode='edge')
    if operator=='central': K=np.array([[0,0,0],[-1,0,1],[0,0,0]])/2
    elif operator=='Prewitt': K=np.tile([-1,0,1],(3,1))/6
    else: K=np.outer([1,2,1],[-1,0,1])/8
    return ndi.correlate(A,K,mode='reflect'),ndi.correlate(A,K.T,mode='reflect')

def demo(noise=0.05, sigma=1., threshold=.10, operator='Sobel'):
    A=camera(); B=A+noise*np.random.default_rng(42).standard_normal(A.shape); Z=ndi.gaussian_filter(B,sigma) if sigma else B
    gx,gy=derivatives(Z,operator); mag=np.hypot(gx,gy)
    return images([B,gx,gy,mag,mag>threshold],["Input",'Dx','Dy','Magnitude','Thresholded edges'],[(0,1),(-.3,.3),(-.3,.3),(0,.3),(0,1)],['gray','RdBu_r','RdBu_r','gray','gray'])

def demo_laplacian(noise=.04, sigma=.6, alpha=.65):
    A=camera(); B=A+noise*np.random.default_rng(42).standard_normal(A.shape)
    Z=ndi.gaussian_filter(B,sigma) if sigma else B
    L=ndi.laplace(Z,mode='reflect'); sharp=Z-alpha*L
    return images([B,Z,L,sharp],['Noisy input','Before sharpening','Signed Laplacian','Sharpened'],[(0,1),(0,1),(-.5,.5),(0,1)],['gray','gray','RdBu_r','gray'])

def demo_kirsch(noise=.03, sigma=.7, threshold=1.):
    A=camera(); B=A+noise*np.random.default_rng(42).standard_normal(A.shape)
    Z=ndi.gaussian_filter(B,sigma) if sigma else B
    perimeter=[(0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0)]
    masks=[]
    for r in range(8):
        K=np.full((3,3),-3.); K[1,1]=0
        for k in range(3): K[perimeter[(r+k)%8]]=5
        masks.append(K)
    response=np.stack([ndi.correlate(Z,K,mode='reflect') for K in masks])
    magnitude=response.max(0); direction=response.argmax(0)
    direction=np.ma.masked_where(magnitude<threshold,direction)
    return images([B,magnitude,direction,magnitude>threshold],['Input','Max response','Compass direction','Thresholded edges'],[(0,1),(0,8),(0,7),(0,1)],['gray','gray','twilight','gray'])

if __name__ == "__main__":
    demo()
    plt.show()
