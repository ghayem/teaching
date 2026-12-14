"""Generate the original 1D gradient/Laplacian illustration from CM5."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
x=np.arange(-20,21); a=(x>=0).astype(float)
g=np.diff(a,prepend=a[0]);l=np.diff(g,prepend=g[0])
fig,axs=plt.subplots(1,3,figsize=(9.2,2.7),sharex=True)
axs[0].step(x,a,where='mid');axs[1].stem(x,abs(g),basefmt=' ');axs[2].stem(x,l,basefmt=' ')
for ax,title in zip(axs,['Intensity step','Gradient magnitude','Second derivative']):
 ax.set_title(title);ax.set_xlabel('Position');ax.grid(alpha=.15);ax.set_xlim(-20,20)
fig.tight_layout();out=Path(__file__).parent/'assets';out.mkdir(exist_ok=True);fig.savefig(out/'gradlap_demo.png',dpi=180,bbox_inches='tight');plt.show()
