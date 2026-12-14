"""CM7: original primal-dual TV deconvolution implementation (periodic operators)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider,Button
from scipy.ndimage import gaussian_filter
from skimage import data,transform

A=transform.resize(data.shepp_logan_phantom(),(128,128),anti_aliasing=True)
imp=np.zeros_like(A);imp[0,0]=1;H=np.fft.fft2(gaussian_filter(imp,1.8,mode='wrap'))
B=np.fft.ifft2(H*np.fft.fft2(A)).real+.02*np.random.default_rng(42).standard_normal(A.shape);Bf=np.fft.fft2(B)

def grad(x): return np.stack((np.roll(x,-1,axis=0)-x,np.roll(x,-1,axis=1)-x))
def adj(p): return np.roll(p[0],1,axis=0)-p[0]+np.roll(p[1],1,axis=1)-p[1]
# Check the adjoint property for the boundary convention.
rng=np.random.default_rng(7);z=rng.normal(size=A.shape);p=rng.normal(size=(2,*A.shape));assert np.allclose(np.sum(grad(z)*p),np.sum(z*adj(p)))

def restore(lam,iters=300):
    tau,sigma=.25,.4 # tau*sigma*||grad||² < 1 (||grad||² <= 8)
    x=B.copy();bar=x.copy();p=np.zeros((2,*x.shape))
    for _ in range(iters):
        p=p+sigma*grad(bar)
        p=p/np.maximum(1,np.linalg.norm(p,axis=0)/lam)
        old=x;z=x-tau*adj(p)
        x=np.fft.ifft2((np.fft.fft2(z)+tau*H.conj()*Bf)/(1+tau*abs(H)**2)).real
        bar=2*x-old
    return x

fig,ax=plt.subplots(1,3,figsize=(10,4.5));plt.subplots_adjust(bottom=.2)
weight=Slider(fig.add_axes([.22,.12,.64,.03]),'TV λ',.001,.07,valinit=.015)
button=Button(fig.add_axes([.4,.035,.2,.05]),'Recompute')
def update(_=None):
    x=restore(weight.val)
    for a,z,t in zip(ax,[A,B,x],['Reference','Blur + noise',f'TV: PSNR {-10*np.log10(np.mean((x-A)**2)):.1f} dB']):
        a.clear();a.imshow(z,cmap='gray',vmin=0,vmax=1);a.set_title(t);a.axis('off')
    fig.canvas.draw_idle()
button.on_clicked(update);update();plt.show()
