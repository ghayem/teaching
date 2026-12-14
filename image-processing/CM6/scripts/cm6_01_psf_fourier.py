"""CM6: simulate a Gaussian PSF and inspect its Fourier response."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.ndimage import gaussian_filter
from skimage import data,transform

A=transform.resize(data.camera(),(192,192),anti_aliasing=True)
imp=np.zeros_like(A);imp[0,0]=1
noise=np.random.default_rng(42).standard_normal(A.shape)
fig,ax=plt.subplots(1,3,figsize=(11,4.8));plt.subplots_adjust(bottom=.23)
width=Slider(fig.add_axes([.22,.13,.63,.03]),'PSF σ (px)',.3,7,valinit=2)
sigma=Slider(fig.add_axes([.22,.07,.63,.03]),'Noise σ',0,.08,valinit=.015)
def update(_=None):
    h=gaussian_filter(imp,width.val,mode='wrap');H=np.fft.fft2(h)
    B=np.fft.ifft2(H*np.fft.fft2(A)).real+sigma.val*noise
    for p,z,t,c in zip(ax,[A,B,np.abs(np.fft.fftshift(H))],['Reference','Blur + noise','Magnitude of OTF'],['gray','gray','magma']):
        p.clear();p.imshow(z,cmap=c,vmin=0,vmax=1);p.set_title(t);p.axis('off')
    fig.canvas.draw_idle()
width.on_changed(update);sigma.on_changed(update);update();plt.show()
