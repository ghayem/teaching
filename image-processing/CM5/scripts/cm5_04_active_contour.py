"""CM5: snake initialization and geometric regularity using scikit-image."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.ndimage import gaussian_filter
from skimage.segmentation import active_contour

Y,X=np.mgrid[:128,:128]
A=gaussian_filter(.15+.65*((X-64)**2/30**2+(Y-64)**2/38**2<1),1.5)
A+=.025*np.random.default_rng(42).standard_normal(A.shape)
smoothed=gaussian_filter(A,1.2)
t=np.linspace(0,2*np.pi,100,endpoint=False)
fig,ax=plt.subplots(figsize=(7,7));plt.subplots_adjust(bottom=.24)
radius=Slider(fig.add_axes([.23,.14,.63,.03]),'Initial radius',20,56,valinit=46)
bend=Slider(fig.add_axes([.23,.09,.63,.03]),'Bending β',.1,10,valinit=5)
button=Button(fig.add_axes([.38,.025,.24,.045]),'Evolve contour')

def draw(_=None):
    start=np.column_stack([64+radius.val*np.sin(t),64+radius.val*np.cos(t)])
    final=active_contour(smoothed,start,alpha=.015,beta=bend.val,gamma=.01,w_line=0,w_edge=1,max_num_iter=500,convergence=.05)
    ax.clear();ax.imshow(A,cmap='gray',vmin=0,vmax=1)
    for curve,c,l in [(start,'#53D6D0','Initial'),(final,'#FFB35C','Final')]:
        q=np.vstack([curve,curve[0]]);ax.plot(q[:,1],q[:,0],color=c,lw=2,label=l)
    ax.legend(loc='upper right');ax.set_title('Edge-driven snake: initialization matters');ax.axis('off');fig.canvas.draw_idle()
button.on_clicked(draw);draw();plt.show()
