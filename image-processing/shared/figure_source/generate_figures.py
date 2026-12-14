import os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage import data, transform, restoration, filters, segmentation, measure
from PIL import Image,ImageDraw,ImageFont
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from io import BytesIO
A=os.path.join(os.path.dirname(os.path.abspath(__file__)),'assets'); os.makedirs(A,exist_ok=True); rng=np.random.default_rng(42)
navy='#172B4D'; teal='#007F86'; orange='#D47A36'; gray='#687A8D'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelcolor':navy,'xtick.color':gray,'ytick.color':gray,'text.color':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white'})
def save(fig,n): fig.savefig(A+'/'+n+'.png',dpi=180,bbox_inches='tight',pad_inches=.15);plt.close(fig)
def montage(n,ims,titles,cmaps=None,vranges=None,rows=1):
 c=int(np.ceil(len(ims)/rows)); fig,axes=plt.subplots(rows,c,figsize=(3.05*c,3.05*rows),squeeze=False)
 for i,ax in enumerate(axes.flat):
  ax.axis('off')
  if i>=len(ims):continue
  v=vranges[i] if vranges else (0,1); ax.imshow(ims[i],cmap=cmaps[i] if cmaps else 'gray',vmin=v[0],vmax=v[1]);ax.set_title(titles[i],fontsize=12,pad=8)
 fig.tight_layout(pad=.5);save(fig,n)
def psnr(x,z): return 10*np.log10(1/np.mean((x-z)**2))
def gif(name,frames,ms=350):
 frames[0].save(A+'/'+name+'.gif',save_all=True,append_images=frames[1:],duration=ms,loop=0,disposal=2)
def frame(fig):
 b=BytesIO();fig.savefig(b,format='png',dpi=110,bbox_inches='tight',pad_inches=.15);b.seek(0);im=Image.open(b).convert('RGB');plt.close(fig);return im
# Image consistent example
x=transform.resize(data.camera(),(256,256),anti_aliasing=True); noisy=x+.08*rng.normal(size=x.shape); blur=ndi.gaussian_filter(x,2,mode='wrap'); b=blur+.015*rng.normal(size=x.shape)
montage('cm5_intro',[x,noisy,filters.sobel(noisy)],['Reference image','Noisy observation','Edge response'],vranges=[(0,1),(0,1),(0,.35)])
sob=filters.sobel(x);sobn=filters.sobel(noisy);lap=abs(ndi.laplace(noisy))
montage('edges',[x,sob,noisy,sobn],['Clean','Sobel magnitude','Noisy','Sobel magnitude'],vranges=[(0,1),(0,.35),(0,1),(0,.35)])
sm=ndi.uniform_filter(noisy,7); ga=ndi.gaussian_filter(noisy,1.5)
montage('smoothing',[noisy,sm,ga],['Noisy','7 × 7 mean','Gaussian, σ = 1.5'])
fig,ax=plt.subplots(figsize=(8,2.7)); ix=95;ax.plot(x[ix],c=navy,lw=2,label='Reference');ax.plot(noisy[ix],c=gray,lw=.8,alpha=.7,label='Noisy');ax.plot(sm[ix],c=orange,lw=2,label='7 × 7 mean');ax.set(xlabel='Column index',ylabel='Intensity',ylim=(-.15,1.15));ax.legend(ncol=3,loc='upper center',frameon=False);save(fig,'profile')
imp=x.copy();r=rng.random(x.shape);imp[r<.04]=0;imp[r>.96]=1
montage('median',[imp,ndi.uniform_filter(imp,3),ndi.median_filter(imp,3)],['Impulse noise (8%)','3 × 3 mean','3 × 3 median'])
# synthetic region example + Potts ICM
n=128; yy,xx=np.mgrid[:n,:n]; truth=np.zeros((n,n),int);truth[((xx-43)/29)**2+((yy-61)/41)**2<1]=1;truth[((xx-88)/22)**2+((yy-82)/24)**2<1]=2
mu=np.array([.22,.48,.75]); sig=.13; obs=mu[truth]+sig*rng.normal(size=truth.shape); lab0=np.argmin((obs[...,None]-mu)**2,axis=2); cmap=ListedColormap(['#223A59','#33A6A1','#F5B15C'])
montage('segmentation',[obs,lab0,truth],['Noisy intensity image','Nearest mean (β = 0)','Reference labels'],['gray',cmap,cmap],[(0,1),(0,2),(0,2)])
fig,axs=plt.subplots(1,2,figsize=(8,3));
for i in range(3): axs[0].hist(obs[truth==i],bins=35,alpha=.55,color=cmap(i),label=f'Class {i+1}');axs[1].plot(np.linspace(-.2,1.2,300),((np.linspace(-.2,1.2,300)-mu[i])**2)/(2*sig**2),color=cmap(i),lw=2,label=f'Class {i+1}')
axs[0].set(xlabel='Intensity',ylabel='Count');axs[1].set(xlabel='Intensity',ylabel='Negative log likelihood',ylim=(0,12));axs[0].legend(frameon=False,fontsize=9);save(fig,'likelihood')
def icm(beta,steps=10):
 labels=lab0.copy(); out=[labels.copy()]; D=(obs[...,None]-mu)**2/(2*sig**2); checker=(xx+yy)%2
 for it in range(steps):
  for parity in [0,1]:
   costs=D.copy()
   for k in range(3):
    q=(labels!=k).astype(float); counts=ndi.convolve(q,np.array([[0,1,0],[1,0,1],[0,1,0]]),mode='constant',cval=0);costs[:,:,k]+=beta*counts
   m=checker==parity; labels[m]=np.argmin(costs,axis=2)[m]
  out.append(labels.copy())
 return out
montage('potts',[icm(v)[-1] for v in [0,.45,1.3,3.5]],['β = 0','β = 0.45','β = 1.3','β = 3.5'],[cmap]*4,[(0,2)]*4)
frames=[]
for i,labels in enumerate(icm(1.3,12)):
 fig,axs=plt.subplots(1,2,figsize=(6.4,3.3));
 for ax,z,cm,vm,t in zip(axs,[obs,labels],['gray',cmap],[1,2],['Observation',f'ICM sweep {i:02d}']):ax.imshow(z,cmap=cm,vmin=0,vmax=vm);ax.axis('off');ax.set_title(t)
 fig.tight_layout();frames.append(frame(fig))
gif('potts_icm',frames,400)
# active contour actual morphological Chan Vese supplementary; plus edge-driven example via skimage.active_contour iteration
from skimage.segmentation import active_contour
s=np.linspace(0,2*np.pi,100,endpoint=False); # bright ellipse image, smooth edges
im=.16+.64*(((xx-65)/30)**2+((yy-63)/38)**2<1); im=ndi.gaussian_filter(im,1.4)+.04*rng.normal(size=im.shape); init=np.array([63+47*np.sin(s),65+44*np.cos(s)]).T
snake=init.copy(); snakes=[snake.copy()]
for j in range(14):
 snake=active_contour(ndi.gaussian_filter(im,1.2),snake,alpha=.015,beta=5,gamma=.01,w_line=0,w_edge=1,max_num_iter=12,convergence=.001);snakes.append(snake.copy())
frames=[]
for i,ss in enumerate(snakes):
 fig,ax=plt.subplots(figsize=(4.5,4.2));ax.imshow(im,cmap='gray',vmin=0,vmax=1);q=np.vstack([ss,ss[0]]);ax.plot(q[:,1],q[:,0],color='#F5B15C',lw=2.2);ax.set_title('Initialization' if i==0 else f'After {i*12} iteration budget');ax.axis('off');frames.append(frame(fig))
gif('snake',frames,300)
fig,axs=plt.subplots(1,3,figsize=(9,3.1))
for ax,ss,t in zip(axs,[snakes[0],snakes[5],snakes[-1]],['Initialization','Intermediate','Final iterate']):ax.imshow(im,cmap='gray',vmin=0,vmax=1);q=np.vstack([ss,ss[0]]);ax.plot(q[:,1],q[:,0],color='#F5B15C',lw=2);ax.set_title(t);ax.axis('off')
save(fig,'snake_steps')
# patch illustration actual repeated structures: brick
brick=transform.resize(data.brick(),(200,200),anti_aliasing=True);p=(65,73); sz=12; patch=brick[p[0]-sz:p[0]+sz+1,p[1]-sz:p[1]+sz+1];from scipy.signal import correlate2d
from skimage.feature import match_template
score=match_template(brick,patch,pad_input=True);score[p[0]-30:p[0]+30,p[1]-30:p[1]+30]=-1; loc=[]
for j in range(3):q=np.unravel_index(score.argmax(),score.shape);loc.append(q);score[max(0,q[0]-22):q[0]+22,max(0,q[1]-22):q[1]+22]=-1
fig,axs=plt.subplots(1,2,figsize=(8,3.7),gridspec_kw={'width_ratios':[1.4,1]});axs[0].imshow(brick,cmap='gray');axs[0].axis('off');axs[0].set_title('Search beyond adjacent pixels')
for q,c in [(p,orange)]+[(q,teal) for q in loc]:axs[0].add_patch(Rectangle((q[1]-sz,q[0]-sz),2*sz+1,2*sz+1,fill=False,color=c,lw=2.3))
axs[1].imshow(patch,cmap='gray',vmin=0,vmax=1);axs[1].axis('off');axs[1].set_title('Reference patch');save(fig,'patches')
noisybrick=brick+.09*rng.normal(size=brick.shape); nl=restoration.denoise_nl_means(noisybrick,h=.035,sigma=.09,patch_size=7,patch_distance=15,fast_mode=True); g=ndi.gaussian_filter(noisybrick,1)
montage('nlm',[noisybrick,g,nl],['Noisy texture',f'Gaussian · {psnr(brick,g):.1f} dB',f'Non-local means · {psnr(brick,nl):.1f} dB'])
# CM6
montage('forward',[x,blur,b],['Original A','Blur h ∗ A','Observed B'])
ks=41; u,v=np.mgrid[-20:21,-20:21];pg=np.exp(-(u*u+v*v)/(2*3**2));pg/=pg.sum();pm=np.zeros_like(pg);pm[20,10:31]=1/21; rr=np.sqrt(u*u+v*v);from scipy.special import j1
z=rr*1.1; pa=np.ones_like(z,dtype=float);mask=z!=0;pa[mask]=(2*j1(z[mask])/z[mask])**2;pa/=pa.sum()
fig,axs=plt.subplots(2,3,figsize=(8.7,5.3));
for i,(k,t) in enumerate(zip([pg,pm,pa],['Gaussian','Horizontal motion','Airy-like diffraction'])):
 axs[0,i].imshow(k,cmap='magma',vmin=0,vmax=k.max());axs[0,i].set_title(t);axs[0,i].axis('off');axs[1,i].imshow(ndi.convolve(x,k,mode='wrap'),cmap='gray',vmin=0,vmax=1);axs[1,i].axis('off')
fig.tight_layout();save(fig,'psf')
# fft frequencies Gaussian kernel periodic
f=np.fft.fftfreq(256);fx,fy=np.meshgrid(f,f);hf=np.exp(-2*np.pi**2*2**2*(fx**2+fy**2));# use exact FFT blur from impulse
impulse=np.zeros_like(x);impulse[0,0]=1; hf=np.fft.fft2(ndi.gaussian_filter(impulse,2,mode='wrap')); B=np.fft.fft2(b)
fig,ax=plt.subplots(figsize=(8.2,3)); f1=np.linspace(-.5,.5,1201); Hbox=np.sum(np.exp(-2j*np.pi*f1[:,None]*np.arange(-2,3)),axis=1).real/5;ax.plot(f1,Hbox,label='5-point mean',color=teal,lw=2.5);ax.plot(f1,np.exp(-2*np.pi**2*2**2*f1*f1),label='Gaussian (continuous model)',color=orange,lw=2);ax.axhline(0,color=gray,lw=.8);ax.set(xlabel='Spatial frequency (cycles/pixel)',ylabel='Frequency response');ax.legend(frameon=False);ax.grid(alpha=.15);save(fig,'response')
fig,axs=plt.subplots(1,2,figsize=(8,3.6));axs[0].imshow(np.log1p(abs(np.fft.fftshift(np.fft.fft2(x)))),cmap='magma');axs[0].set_title('Log spectrum of A');axs[1].imshow(abs(np.fft.fftshift(hf)),cmap='magma',vmin=0,vmax=1);axs[1].set_title('|H|: Gaussian low pass');[ax.axis('off') for ax in axs];save(fig,'spectrum')
inv=np.fft.ifft2(B*np.conj(hf)/np.maximum(abs(hf)**2,1e-10)).real
D2=4*np.sin(np.pi*fx)**2+4*np.sin(np.pi*fy)**2
def rls(a):return np.fft.ifft2(B*np.conj(hf)/(abs(hf)**2+a*D2)).real
reg=rls(.004)
montage('inverse',[b,inv,reg,x],['Observed','Naive inverse (clipped view)',f'Regularized · {psnr(x,reg):.1f} dB','Reference'])
fig,ax=plt.subplots(figsize=(7.8,3.5)); sv=np.geomspace(1,1e-4,9);ax.semilogy(np.arange(1,10),sv,'o-',c=teal,label='Singular values σᵢ');ax.semilogy(np.arange(1,10),1/sv,'s-',c=orange,label='Inverse gain 1/σᵢ');ax.set(xlabel='Mode index',ylabel='Magnitude (log scale)');ax.legend(frameon=False);ax.grid(alpha=.2);save(fig,'svd')
# CM7
alphas=[.00002,.004,.12]; rr=[rls(a) for a in alphas];montage('alphas',[b]+rr,['Observed']+[f'α = {a:g} · {psnr(x,z):.1f} dB' for a,z in zip(alphas,rr)])
fig,ax=plt.subplots(figsize=(8.6,3));row=110;ax.plot(x[row],lw=2,c=navy,label='Reference');ax.plot(b[row],lw=1,c=gray,label='Observed');
for z,a,c in zip(rr,alphas,['#B13B58',teal,orange]):ax.plot(z[row],lw=1.6,c=c,label=f'α = {a:g}')
ax.set(xlabel='Column',ylabel='Intensity',ylim=(-.2,1.2));ax.legend(ncol=3,fontsize=9,frameon=False);save(fig,'alphaprofile')
# L curve residual vs regularizer
asweep=np.logspace(-6,1,48); res=[];regn=[];pns=[]
for a in asweep:
 z=rls(a);res.append(np.linalg.norm(np.fft.ifft2(hf*np.fft.fft2(z)).real-b));regn.append(np.sqrt(np.sum((np.roll(z,1,0)-z)**2+(np.roll(z,1,1)-z)**2)));pns.append(psnr(x,z))
fig,axs=plt.subplots(1,2,figsize=(9,3.5));axs[0].loglog(res,regn,c=teal,lw=2.5);axs[0].set(xlabel='Residual norm',ylabel='Gradient norm',title='L-curve');axs[1].semilogx(asweep,pns,c=orange,lw=2.5);axs[1].set(xlabel='α',ylabel='PSNR (dB)',title='With reference only');[ax.grid(alpha=.15) for ax in axs];save(fig,'lcurve')
t=np.linspace(-2,2,401);T=.55;fig,ax=plt.subplots(figsize=(7,3.5));ax.plot(t,t*t,label='Quadratic',c=navy,lw=2);ax.plot(t,abs(t),label='Absolute (TV)',c=teal,lw=2);ax.plot(t,np.sqrt(t*t+T*T)-T,label='Smooth absolute',c=orange,lw=2);ax.plot(t,np.minimum(t*t,T*T),label='Truncated quadratic',c='#A43A6C',lw=2);ax.set(xlabel='Neighbor difference t',ylabel='Penalty φ(t)',ylim=(0,4.1));ax.legend(frameon=False,ncol=2);ax.grid(alpha=.15);save(fig,'penalties')
# 1D denoising with quadratic and TV
N=200;s0=np.zeros(N)+.15;s0[45:105]=.75;s0[105:155]=.36;s0[155:]=.88; sy=s0+.11*rng.normal(size=N);fq=np.fft.fftfreq(N);sls=np.fft.ifft(np.fft.fft(sy)/(1+6*4*np.sin(np.pi*fq)**2)).real;stv=restoration.denoise_tv_chambolle(sy,weight=.16,channel_axis=None)
fig,axs=plt.subplots(3,1,figsize=(9,5.2),sharex=True)
for ax,z,t,c in zip(axs,[sy,sls,stv],['Observation','Quadratic gradient penalty','Total variation'],[gray,orange,teal]):ax.plot(s0,c=navy,lw=1.6,ls='--',label='Reference');ax.plot(z,c=c,lw=1.4);ax.set_ylim(-.12,1.18);ax.set_ylabel(t,fontsize=9);ax.grid(alpha=.12)
axs[-1].set_xlabel('Sample index');save(fig,'tv1d')
ph=transform.resize(data.shepp_logan_phantom(),(192,192),anti_aliasing=True); pn=ph+.065*rng.normal(size=ph.shape);f1=np.fft.fftfreq(192);px,py=np.meshgrid(f1,f1);Dph=4*np.sin(np.pi*px)**2+4*np.sin(np.pi*py)**2;pl2=np.fft.ifft2(np.fft.fft2(pn)/(1+1.4*Dph)).real;ptv=restoration.denoise_tv_chambolle(pn,weight=.055,channel_axis=None)
montage('tv2d',[ph,pn,pl2,ptv],['Reference',f'Noisy · {psnr(ph,pn):.1f} dB',f'L2 · {psnr(ph,pl2):.1f} dB',f'TV · {psnr(ph,ptv):.1f} dB'],vranges=[(0,.65)]*4)
# Actual TV deconvolution via PDHG with data term smooth gradient, Chambolle-Pock: prox f data solved FFT, dual projection
lam=.009; tau=.2; sigma=.4; # tau*sigma*8<1
cur=b.copy();bar=cur.copy();p=np.zeros((2,)+x.shape)
def grad(a):return np.stack([np.roll(a,-1,axis=0)-a,np.roll(a,-1,axis=1)-a])
def adj(q):return np.roll(q[0],1,axis=0)-q[0]+np.roll(q[1],1,axis=1)-q[1]
for i in range(400):
 p+=sigma*grad(bar);p/=np.maximum(1,np.linalg.norm(p,axis=0)/lam);prev=cur;z=cur-tau*adj(p);cur=np.fft.ifft2((np.fft.fft2(z)+tau*np.conj(hf)*B)/(1+tau*abs(hf)**2)).real;bar=2*cur-prev
montage('tv_deconv',[b,reg,cur,x],['Blur + noise',f'Quadratic · {psnr(x,reg):.1f} dB',f'TV · {psnr(x,cur):.1f} dB','Reference'])
# convergence GD versus CG illustration
Q=np.array([[7.,5.5],[5.5,7.]]); v0=np.array([2.5,-1.2]); gd=[v0]; cg=[v0];r=-Q@v0;d=r.copy()
for i in range(17):g=Q@gd[-1];a=(g@g)/(g@Q@g);gd.append(gd[-1]-a*g)
for i in range(2):a=(r@r)/(d@Q@d);xn=cg[-1]+a*d;rn=r-a*Q@d;cg.append(xn);d=rn+(rn@rn)/(r@r)*d;r=rn
z1,z2=np.meshgrid(np.linspace(-3,3,250),np.linspace(-3,3,250));Z=.5*(Q[0,0]*z1*z1+2*Q[0,1]*z1*z2+Q[1,1]*z2*z2)
def gdfig(i):
 fig,ax=plt.subplots(figsize=(5.4,4.6));ax.contour(z1,z2,Z,levels=[.1,.5,1,2,4,8,16,30],colors='#C0CCD7');G=np.array(gd[:i+1]);C=np.array(cg[:min(i+1,3)]);ax.plot(G[:,0],G[:,1],'o-',c=orange,lw=1.7,ms=3,label='Steepest descent');ax.plot(C[:,0],C[:,1],'s-',c=teal,lw=2,ms=5,label='Conjugate gradient');ax.scatter([0],[0],c=navy,s=40,marker='*');ax.set(xlim=(-3,3),ylim=(-3,3),xlabel='x₁',ylabel='x₂',title=f'Iteration {i:02d}');ax.legend(loc='upper right',frameon=False,fontsize=8);ax.set_aspect('equal');return fig
save(gdfig(17),'descent');gif('descent_anim',[frame(gdfig(i)) for i in range(18)],260)
print('assets',len(os.listdir(A)))

# Additional animation: deterministic two-mode inverse
frames=[]
for eps in np.geomspace(1,0.001,16):
 fig,axs=plt.subplots(1,2,figsize=(7.1,3.8))
 axs[0].bar([0,1],[eps,eps+.01],color=[teal,orange],width=.55);axs[0].set_yscale('log');axs[0].set_ylim(.0007,1.5);axs[0].set_xticks([0,1],['Noiseless','Noisy']);axs[0].set_ylabel('Second measurement y₂ (log scale)');axs[0].set_title(f'ε = {eps:.4f}');axs[0].grid(axis='y',alpha=.15)
 axs[1].bar([0,1],[1,1+.01/eps],color=[teal,orange],width=.55);axs[1].set_yscale('log');axs[1].set_ylim(.8,13);axs[1].set_xticks([0,1],['True x₂','Inverse x̂₂']);axs[1].set_ylabel('Second image mode (log scale)');axs[1].set_title(f'κ₂(H) = {1/eps:.1f}');axs[1].grid(axis='y',alpha=.15)
 for ax in axs: ax.tick_params(axis='x',labelsize=10)
 fig.tight_layout(pad=1.5); b0=BytesIO();fig.savefig(b0,format='png',dpi=105);b0.seek(0);frames.append(Image.open(b0).convert('RGB'));plt.close(fig)
gif('condition_anim',frames,400)
