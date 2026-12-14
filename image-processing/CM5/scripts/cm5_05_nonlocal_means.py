"""CM5: see how patch matching differs from a local Gaussian filter."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.ndimage import gaussian_filter
from skimage import data,transform,restoration

A=transform.resize(data.brick(),(144,144),anti_aliasing=True)
sigma=.09;B=A+sigma*np.random.default_rng(42).standard_normal(A.shape)
fig,ax=plt.subplots(1,3,figsize=(11,4.5));plt.subplots_adjust(bottom=.20)
h=Slider(fig.add_axes([.22,.12,.64,.03]),'Similarity h',.015,.15,valinit=.06)
button=Button(fig.add_axes([.40,.035,.20,.05]),'Recompute')
def psnr(z): return -10*np.log10(np.mean((z-A)**2))
def update(_=None):
    G=gaussian_filter(B,1)
    N=restoration.denoise_nl_means(B,h=h.val,sigma=sigma,patch_size=7,patch_distance=12,fast_mode=True)
    for p,z,t in zip(ax,[B,G,N],['Noisy',f'Gaussian: {psnr(G):.1f} dB',f'Nonlocal: {psnr(N):.1f} dB']):
        p.clear();p.imshow(z,cmap='gray',vmin=0,vmax=1);p.set_title(t);p.axis('off')
    fig.canvas.draw_idle()
button.on_clicked(update);update();plt.show()
