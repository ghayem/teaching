"""CM5: compare local filters and derivatives. Move the sliders in class."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.ndimage import gaussian_filter, median_filter, sobel, laplace
from skimage import data, transform

A = transform.resize(data.camera(), (192, 192), anti_aliasing=True)
rng = np.random.default_rng(42)
noise = rng.standard_normal(A.shape)
u = rng.random(A.shape)
fig, ax = plt.subplots(2, 3, figsize=(11, 7))
plt.subplots_adjust(bottom=.22)
noise_slider = Slider(fig.add_axes([.22,.13,.62,.03]), 'Gaussian noise σ', 0,.22,valinit=.08)
blur_slider = Slider(fig.add_axes([.22,.08,.62,.03]), 'Smoothing σ', .1,5,valinit=1.3)
imp_slider = Slider(fig.add_axes([.22,.03,.62,.03]), 'Impulse fraction', 0,.25,valinit=.03)

def update(_=None):
    B = A + noise_slider.val*noise
    B = np.where(u < imp_slider.val/2, 0, np.where(u > 1-imp_slider.val/2,1,B))
    G = gaussian_filter(B, blur_slider.val)
    M = median_filter(B, size=3)
    # scipy's Sobel has an unnormalized derivative kernel; divide by 8.
    mag = np.hypot(sobel(B,axis=0),sobel(B,axis=1))/8
    L = laplace(B)
    for a,z,t,lim in zip(ax.flat,[A,B,G,M,mag,L],['Reference','Observation','Gaussian','Median 3×3','Sobel magnitude','Signed Laplacian'],[(0,1)]*4+[(0,.4),(-1,1)]):
        a.clear(); a.imshow(z,cmap='gray' if t!='Signed Laplacian' else 'RdBu_r',vmin=lim[0],vmax=lim[1]); a.set_title(t); a.axis('off')
    fig.canvas.draw_idle()
for slider in (noise_slider,blur_slider,imp_slider): slider.on_changed(update)
update(); plt.show()
