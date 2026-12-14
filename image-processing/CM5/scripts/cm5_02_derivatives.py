"""CM5: first versus second derivatives of an edge. Change width and noise."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.ndimage import gaussian_filter1d

x = np.arange(-50,51)
step = (x >= 0).astype(float)
noise = np.random.default_rng(42).standard_normal(len(x))
fig, ax = plt.subplots(3,1,figsize=(9,7),sharex=True)
plt.subplots_adjust(bottom=.19,hspace=.45)
width = Slider(fig.add_axes([.22,.10,.62,.03]),'Edge width σ',.15,8,valinit=2)
sigma = Slider(fig.add_axes([.22,.05,.62,.03]),'Noise σ',0,.15,valinit=0)
def update(_=None):
    a = gaussian_filter1d(step,width.val)+sigma.val*noise
    # Central first difference and centered second difference at interior samples.
    d1 = (a[2:]-a[:-2])/2
    d2 = a[2:]-2*a[1:-1]+a[:-2]
    for p,z,xx,t,c in zip(ax,[a,d1,d2],[x,x[1:-1],x[1:-1]],['Intensity','First derivative','Second derivative'],['#172B4D','#007F86','#D47A36']):
        p.clear(); p.plot(xx,z,color=c,lw=2);p.axhline(0,color='.7',lw=.8);p.grid(alpha=.2);p.set_ylabel(t);p.set_xlim(-50,50)
    ax[-1].set_xlabel('Position');fig.canvas.draw_idle()
width.on_changed(update);sigma.on_changed(update);update();plt.show()
