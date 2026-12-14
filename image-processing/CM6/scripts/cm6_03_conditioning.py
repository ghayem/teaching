"""CM6: a two-mode inverse problem with adjustable singular value."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

fig,ax=plt.subplots(1,2,figsize=(9,4.5));plt.subplots_adjust(bottom=.22)
logeps=Slider(fig.add_axes([.22,.12,.62,.03]),'log10 ε',-4,0,valinit=-2)
noise=Slider(fig.add_axes([.22,.06,.62,.03]),'Noise n₂',-.02,.02,valinit=.01)
x=np.ones(2)
def update(_=None):
    eps=10**logeps.val;H=np.diag([1.,eps]);n=np.array([0.,noise.val]);y=H@x+n;est=np.linalg.solve(H,y)
    for p,v,w,t in [(ax[0],H@x,y,'Measurements'),(ax[1],x,est,'Reconstructed modes')]:
        p.clear();p.bar(np.arange(2)-.18,v,width=.36,label='True / noiseless');p.bar(np.arange(2)+.18,w,width=.36,label='Noisy / recovered');p.set_xticks([0,1],['Mode 1','Mode 2']);p.set_title(t);p.legend(fontsize=9);p.axhline(0,color='.5',lw=.8)
    fig.suptitle(f'κ₂(H) = {1/eps:.1f}    |    error in x₂ = {est[1]-1:+.3g}');fig.canvas.draw_idle()
logeps.on_changed(update);noise.on_changed(update);update();plt.show()
