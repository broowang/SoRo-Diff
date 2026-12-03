
import numpy as np

def cross(a,b):return a[0]*b[1]-a[1]*b[0]


def verified_convex(loop):
    p=np.asarray(loop)[:,:2];edge=np.roll(p,-1,axis=0)-p
    if np.min(np.linalg.norm(edge,axis=1))<1e-10:return False
    rel=p[None,:,:]-p[:,None,:]
    side=edge[:,None,0]*rel[:,:,1]-edge[:,None,1]*rel[:,:,0]
    nxt=np.roll(edge,-1,axis=0);angles=np.arctan2(edge[:,0]*nxt[:,1]-edge[:,1]*nxt[:,0],(edge*nxt).sum(1))
    return bool((np.all(side>=-1e-10) or np.all(side<=1e-10)) and abs(abs(angles.sum())-2*np.pi)<1e-6)


def polygon_triangles(points):
    raw=np.asarray(points)
    if not np.isfinite(raw).all():raise ValueError('nonfinite end polygon')
    if raw.shape[1]==3 and np.ptp(raw[:,2])>1e-8:raise ValueError('end polygon is not in its fixed Z plane')
    p=raw[:,:2];n=len(p)
    area=sum(cross(p[i],p[(i+1)%n]) for i in range(n))/2
    if abs(area)<1e-12:raise ValueError('degenerate end polygon')
    order=list(range(n)) if area>0 else list(range(n-1,-1,-1));out=[]

    for i in range(n):
        a,b=p[i],p[(i+1)%n]
        for j in range(i+1,n):
            if j in (i,(i+1)%n) or (j+1)%n==i:continue
            c,d=p[j],p[(j+1)%n]
            if cross(b-a,c-a)*cross(b-a,d-a)<-1e-18 and cross(d-c,a-c)*cross(d-c,b-c)<-1e-18:
                raise ValueError('self-intersecting end polygon')
    while len(order)>3:
        found=False
        for k in range(len(order)):
            a,b,c=order[k-1],order[k],order[(k+1)%len(order)]
            if cross(p[b]-p[a],p[c]-p[b])<=1e-12:continue
            others=[j for j in order if j not in (a,b,c)]
            def contained(q):
                return min(cross(p[b]-p[a],q-p[a]),cross(p[c]-p[b],q-p[b]),cross(p[a]-p[c],q-p[c]))>=-1e-12
            if any(contained(p[j]) for j in others):continue
            out.append((a,b,c));order.pop(k);found=True;break
        if not found:raise ValueError('end polygon triangulation unresolved; do not assume fan/star shape')
    out.append(tuple(order));return np.asarray(out,dtype=int)


def mesh(surface,cap=True):
    s=np.asarray(surface);h,w=s.shape[0],s.shape[1]-1;vertices=s[:,:-1].reshape(-1,3)
    a=(np.arange(h-1)[:,None]*w+np.arange(w)).ravel();b=(np.arange(h-1)[:,None]*w+(np.arange(w)+1)%w).ravel()
    faces=np.r_[np.stack([a,b,a+w],1),np.stack([b,b+w,a+w],1)]
    if cap:
        vertices=np.r_[vertices,s[0,:-1].mean(0)[None],s[-1,:-1].mean(0)[None]]
        for end,offset,center in [(0,0,h*w),(-1,(h-1)*w,h*w+1)]:
            loop=s[end,:-1,:2];convex=verified_convex(loop)
            if convex:
                j=np.arange(w);capfaces=np.stack([offset+j,offset+(j+1)%w,np.full(w,center)],1)
                if end==0:capfaces=capfaces[:,::-1]
            else:
                capfaces=polygon_triangles(s[end,:-1])+offset
                signed=sum(cross(loop[j],loop[(j+1)%w]) for j in range(w))
                if (end==0 and signed>0) or (end==-1 and signed<0):capfaces=capfaces[:,::-1]
            faces=np.r_[faces,capfaces]
    return vertices,faces
