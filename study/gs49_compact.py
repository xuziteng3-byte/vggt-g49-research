"""G49 deployable geometry, with no prior experiment files, score probes or reference maps."""
from gs01_train import setup,fit,torch,T,npy,np,N,timer
from gs01_core import unpack,raster
from gs39 import mix,field
from gs46 import halfpose,probes
from gs47 import project,adjust
from gs_surface_protect import pack_early,read_surface

def seed(obs,rs):
    e,k,d,rgb=[obs[t] for t in ('e','k','d','rgb')]
    b,h,w=d.shape
    assert b==12
    rng=np.random.default_rng(rs)
    v=np.repeat(np.arange(b),N//b)
    y,x=np.divmod(np.concatenate([rng.choice(h*w,N//b,replace=False) for _ in range(b)]),w)
    z=d[v,y,x]
    def mv(M,p):return np.einsum('ijk,ik->ij',M,p)
    raw=np.zeros((N,14))
    raw[:,:3]=mv(e[v,:,:3].transpose(0,2,1),mv(np.linalg.inv(k)[v],np.stack((x,y,np.ones(N)),1))*z[:,None]-e[v,:,3])
    c=np.clip(rgb[v,y,x],.005,.995)
    raw[:,3:6]=np.log(c/(1-c));raw[:,6]=-.25
    raw[:,7:10]=np.log(2.1*z/k[v,0,0])[:,None];raw[:,10]=1
    return v,T(raw)

def trajectory(obs,rs):
    v,a=seed(obs,rs)
    st=setup(obs,rs)
    state=fit(st,(a,torch.zeros_like(a),torch.zeros_like(a)),0,120)[0]
    return v,a,st,state

def support(obs,early,cams):
    rows=list(obs['e'])+[halfpose(x,y) for x,y in zip(obs['e'],obs['e'][1:])]
    views=[]
    p,c,a,r,q=unpack(early)
    for row,cam in zip(rows,cams+probes(obs)):
        alpha=raster(cam,p,torch.ones_like(c),a,r,q)[0][0]
        views.append((cam,T(row[2]),torch.where(alpha>=.2,alpha.clamp_max(.25),0.)))
    return views

def primary(obs,rs=2027):
    start=timer()
    v,a,st,state=trajectory(obs,rs)
    b=state[0]
    early=timer()
    t,_=field(obs,{'seed_source':v},a,b)
    x=mix(a,b,t)
    mid=timer()
    views=support(obs,b,st[0])
    u=adjust(x,b,views)
    y=project(x,u)
    assert y.isfinite().all()
    packed=pack_early(npy(b))
    done=timer()
    return y,packed,dict(fit=early-start,progress=mid-early,protect=done-mid,total=done-start),(v,a,st,state,t,x,views,u)
