"""CM7: compare quadratic and TV denoising on a piecewise-constant signal."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from skimage.restoration import denoise_tv_chambolle

x=np.repeat([.15,.75,.36,.88],[45,60,50,45]);y=x+.11*np.random.default_rng(42).standard_normal(x.size)
f=np.fft.fftfreq(x.size);D2=4*np.sin(np.pi*f)**2
fig,ax=plt.subplots(3,1,figsize=(10,7),sharex=True);plt.subplots_adjust(bottom=.21,hspace=.46)
alpha=Slider(fig.add_axes([.23,.12,.63,.03]),'L2 log10 α',-2,2,valinit=.8)
lam=Slider(fig.add_axes([.23,.06,.63,.03]),'TV λ',0.001,.8,valinit=.16)
def update(_=None):
    l2=np.fft.ifft(np.fft.fft(y)/(1+10**alpha.val*D2)).real
    tv=denoise_tv_chambolle(y,weight=lam.val,channel_axis=None)
    for p,z,t in zip(ax,[y,l2,tv],['Noisy data','Quadratic gradient penalty (periodic)','TV (nonperiodic)']):
        p.clear();p.plot(x,'--',lw=1.5,label='Reference');p.plot(z,lw=1.5,label=t);p.set_ylim(-.25,1.25);p.legend(loc='upper left',fontsize=8);p.grid(alpha=.15)
    fig.canvas.draw_idle()
alpha.on_changed(update);lam.on_changed(update);update();plt.show()
