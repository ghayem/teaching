"""CM7: original NumPy objective + analytic gradient, solved with SciPy L-BFGS."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize,check_grad

rng=np.random.default_rng(42);n=80
truth=np.repeat([.2,.8,.4,.9],20)
H=.5*np.eye(n)+.25*np.roll(np.eye(n),1,axis=1)+.25*np.roll(np.eye(n),-1,axis=1)
D=np.diff(np.eye(n),axis=0);y=H@truth+.07*rng.standard_normal(n);alpha=.25

def obj_quad(x,y,H,D,alpha):
    r=H@x-y;d=D@x
    f=.5*(r@r+alpha*(d@d))
    g=H.T@r+alpha*(D.T@d)
    return f,g

x0=np.zeros(H.shape[1]);fun=lambda x:obj_quad(x,y,H,D,alpha)
err=check_grad(lambda x:fun(x)[0],lambda x:fun(x)[1],rng.normal(size=n))
assert err<1e-4,err
history=[fun(x0)[0]]
res=minimize(fun,x0,jac=True,method='L-BFGS-B',callback=lambda x:history.append(fun(x)[0]),options={'gtol':1e-9,'ftol':1e-14,'maxiter':500})
exact=np.linalg.solve(H.T@H+alpha*D.T@D,H.T@y)
assert np.linalg.norm(res.x-exact)<1e-4
print('Success:',res.success,'| objective:',res.fun,'| residual:',np.linalg.norm(H@res.x-y),'| gradient check:',err)
fig,ax=plt.subplots(1,2,figsize=(11,4));ax[0].plot(truth,label='Reference');ax[0].plot(y,label='Observation');ax[0].plot(res.x,label='L-BFGS');ax[0].plot(exact,'--',label='Direct solve');ax[0].legend();ax[0].set_title('Regularized reconstruction');ax[1].semilogy(history);ax[1].set(xlabel='Iteration',ylabel='Objective',title='Convergence');fig.tight_layout();plt.show()
