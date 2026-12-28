"""Geometry-only progress along a sealed optimization trajectory."""
from gs01_train import *
def mix(a,b,t):
    y=torch.lerp(a,b,t[:,None])
    y[:,3:6]=b[:,3:6]
    return y

def progress(g):
    p=g.clamp_min(0)
    p=(p.sum(0)-p.amax(0)).clamp_min(0)
    n=(-g).clamp_min(0).sum(0)
    return ((p-n).clamp_min(0)/(p+n+1e-10)).clamp(0,1)

def controls(t,src,rs):
    rng=np.random.default_rng(rs+390)
    idx=np.arange(len(src))
    for j in np.unique(src):idx[src==j]=rng.permutation(idx[src==j])
    assert np.array_equal(src,src[idx]) and np.array_equal(np.sort(idx),np.arange(len(src)))
    return dict(R=t,P=t[torch.as_tensor(idx,device=t.device)],U=t.mean().expand_as(t))

def losses(x,cam,e,d,w):
    pos,_,a,r,q=unpack(x)
    z=(pos@e[2,:3]+e[2,3]).clamp_min(.01)
    f=torch.stack((torch.ones_like(z),1/z,torch.zeros_like(z)),1)
    y=raster(cam,pos,f,a,r,q,grad=True)[0]
    opacity,inv=y[:2]
    delta=(torch.log(opacity.clamp_min(1e-7))-torch.log((inv*d).clamp_min(1e-7))).clamp(-.2,.2)
    err=(delta.square()+.0004).sqrt()-.02
    return ((.2+(.0-.2+err)*(5*opacity).clamp(0,1))*w).mean()

def field(obs,o,a,b):
    cams=setup(obs)[0];e=T(obs['e']);d=T(obs['d'])
    rank=obs['conf'].reshape(12,-1).argsort(1,kind='stable').argsort(1)
    w=T(.25+.75*rank.reshape(d.shape)/(d[0].numel()-1))
    g=[];delta=[]
    for j,cam in enumerate(cams):
        def loss(x):return losses(x,cam,e[j],d[j],w[j])
        delta.append(loss(a)-loss(b))
        s=torch.zeros_like(a[:,0])
        for m in [.25,.75]:
            t=torch.full_like(s,m,requires_grad=True)
            s-=.5*torch.autograd.grad(loss(mix(a,b,t)),t)[0]
        g.append(s)
    grad=torch.stack(g);delta=torch.stack(delta)
    err=(grad.sum(1)-delta).abs().sum()/delta.abs().sum().clamp_min(1e-9)
    assert grad.isfinite().all()
    grad[torch.as_tensor(o['seed_source'],device='cuda'),torch.arange(len(a),device='cuda')]=0
    return progress(grad),dict(endpoint=float(delta.mean()),relative_defect=float(err))
def build(obs,o,rs):
    a,b=T(o['fork']),T(o['M'])
    t,info=field(obs,o,a,b)
    out={k:npy(mix(a,b,c)) for k,c in controls(t,o['seed_source'],rs).items()}
    return out,dict(info,active=float((t>0).float().mean()),mean=float(t.mean()))

def unit():
    s=progress(T([[1,1,2,3],[0,1,-1,2],[0,0,1,-1]]))
    assert torch.allclose(s,T([0,1,0,1/3]))
    u=controls(s,np.array([0,1,0,1]),5)
    assert torch.allclose(u['U'].mean(),s.mean())
    a=T(np.zeros((2,14)));b=a+1
    assert torch.equal(mix(a,b,T([0,1]))[:,0],T([0,1]))
    # One isotropic primitive at center, approach the target in depth.
    v=T([[0,0,2,0,0,0,2,-2,-2,-2,1,0,0,0]])
    e=np.eye(4)[:3];cam=camera(e,np.array([[28,0,8],[0,28,8],[0,0,1]]),16,16)
    z=T(np.full((16,16),2.15));w=z*0;w[8,8]=1
    def probe(t):
        x=v.clone();x[:,2]=x[:,2]+t
        return losses(x,cam,T(e),z,w)
    t=T([0.]).requires_grad_()
    g=torch.autograd.grad(probe(t),t)[0];fd=(probe(.001)-probe(-.001))/.002
    assert g<0 and abs(g-fd)<abs(fd)*.02,(g,fd)
    print('PASS geometric derivative, leave-one, source quota, endpoints')
