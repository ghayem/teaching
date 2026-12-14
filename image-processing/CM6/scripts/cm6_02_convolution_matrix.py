"""CM6: build Toeplitz and circulant convolution matrices explicitly."""
import numpy as np
import matplotlib.pyplot as plt

N=8;x=np.array([1.,0,0,2,1,0,0,3]);h=np.array([.5,.3,.2])
T=np.zeros((N,N));C=np.zeros_like(T)
for i in range(N):
    for k,hk in enumerate(h):
        if i-k>=0:T[i,i-k]+=hk
        C[i,(i-k)%N]+=hk
hp=np.pad(h,(0,N-len(h)))
y_fft=np.fft.ifft(np.fft.fft(hp)*np.fft.fft(x)).real
assert np.allclose(C@x,y_fft)
assert np.allclose(T@x,np.convolve(x,h)[:N])
fig,ax=plt.subplots(1,3,figsize=(11,4))
for p,M,t in [(ax[0],T,'Zero extension / Toeplitz'),(ax[1],C,'Periodic / circulant')]:
    p.imshow(M,cmap='Blues',vmin=0,vmax=.5);p.set_title(t)
    for i,j in zip(*np.nonzero(M)):p.text(j,i,f'{M[i,j]:g}',ha='center',va='center',fontsize=8)
ax[2].plot(x,'o-',label='Input');ax[2].plot(T@x,'s-',label='Zero extension');ax[2].plot(y_fft,'^-',label='Periodic / FFT');ax[2].legend();ax[2].set_title('Different boundaries, different outputs');fig.tight_layout();plt.show()
