"""CM6: inverse filtering versus a stabilized estimate on identical data."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.ndimage import gaussian_filter
from skimage import data,transform

A=transform.resize(data.camera(),(192,192),anti_aliasing=True)
delta=np.zeros_like(A);delta[0,0]=1;H=np.fft.fft2(gaussian_filter(delta,2,mode='wrap'))
N=np.random.default_rng(42).standard_normal(A.shape)
fig,ax=plt.subplots(1,3,figsize=(11,4.8));plt.subplots_adjust(bottom=.23)
sigma=Slider(fig.add_axes([.23,.13,.62,.03]),'Noise σ',0,.04,valinit=.015)
alpha=Slider(fig.add_axes([.23,.07,.62,.03]),'log10 α',-8,0,valinit=-3)
def update(_=None):
    B=np.fft.ifft2(H*np.fft.fft2(A)).real+sigma.val*N;Y=np.fft.fft2(B)
    # Numerical floor only to avoid division by zero: not true recovery of lost modes.
    inverse=np.fft.ifft2(Y*H.conj()/np.maximum(abs(H)**2,1e-12)).real
    ridge=np.fft.ifft2(Y*H.conj()/(abs(H)**2+10**alpha.val)).real
    for p,z,t in zip(ax,[B,inverse,ridge],['Observation','Naive inverse (floor)','Ridge stabilized']):
        p.clear();p.imshow(z,cmap='gray',vmin=0,vmax=1);p.set_title(f'{t}\nRMSE {np.sqrt(np.mean((z-A)**2)):.3g}');p.axis('off')
    fig.canvas.draw_idle()
sigma.on_changed(update);alpha.on_changed(update);update();plt.show()
