"""CM7: quadratic gradient regularization under periodic boundary conditions."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.ndimage import gaussian_filter
from skimage import data,transform

A=transform.resize(data.camera(),(192,192),anti_aliasing=True)
imp=np.zeros_like(A);imp[0,0]=1
Hf=np.fft.fft2(gaussian_filter(imp,2,mode='wrap'))
B=np.fft.ifft2(Hf*np.fft.fft2(A)).real+.015*np.random.default_rng(42).standard_normal(A.shape)
M,N=B.shape
fy=np.fft.fftfreq(M)[:,None];fx=np.fft.fftfreq(N)[None,:]
D2=4*np.sin(np.pi*fx)**2+4*np.sin(np.pi*fy)**2
Bf=np.fft.fft2(B)

def restore(alpha):
    den=np.abs(Hf)**2+alpha*D2
    assert np.all(den>0)
    return np.fft.ifft2(Hf.conj()*Bf/den).real

fig,ax=plt.subplots(1,3,figsize=(11,4.8));plt.subplots_adjust(bottom=.22)
slider=Slider(fig.add_axes([.23,.09,.63,.03]),'log10 α',-6,0,valinit=-2.4)
def update(_=None):
    Z=restore(10**slider.val)
    for p,z,t in zip(ax[:2],[B,Z],['Blur + noise',f'Restored: PSNR {-10*np.log10(np.mean((A-Z)**2)):.1f} dB']):
        p.clear();p.imshow(z,cmap='gray',vmin=0,vmax=1);p.set_title(t);p.axis('off')
    ax[2].clear();row=80;ax[2].plot(A[row],label='Reference');ax[2].plot(B[row],alpha=.6,label='Observation');ax[2].plot(Z[row],label='Restored');ax[2].set_title('Same row of pixels');ax[2].set_ylim(-.3,1.3);ax[2].legend(fontsize=8);fig.canvas.draw_idle()
slider.on_changed(update);update();plt.show()
