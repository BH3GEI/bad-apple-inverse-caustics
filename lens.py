"""Sample the renderer's Catmull-Rom surface, write binary STL in mm, verify file topology."""
import argparse,json
from pathlib import Path
import numpy as np

def upsample(z,n):
    s=np.linspace(-.5,z.shape[0]-.5,n)
    b=np.floor(s).astype(int);t=s-b
    w=np.array([(-t+2*t*t-t**3)/2,1+(-5*t*t+3*t**3)/2,(t+4*t*t-3*t**3)/2,(-t*t+t**3)/2])
    inds=np.clip(b+np.arange(-1,3)[:,None],0,z.shape[0]-1)
    a=sum(z[:,inds[k]]*w[k] for k in range(4))
    return sum(a[inds[k]]*w[k,:,None] for k in range(4))

def export(z,path,n=641):
    h=upsample(z,n)
    # Flip image-space y to right-handed physical coordinates, retain upward winding.
    h=h[::-1]
    y,x=np.meshgrid(np.linspace(-40,40,n),np.linspace(-40,40,n),indexing='ij')
    v=np.stack((x,y,h+2),-1).reshape(-1,3)
    grid=np.arange(n*n).reshape(n,n)
    a,b,c,d=[u.ravel() for u in (grid[:-1,:-1],grid[:-1,1:],grid[1:,1:],grid[1:,:-1])]
    rim=np.concatenate((grid[0,:-1],grid[:-1,-1],grid[-1,:0:-1],grid[:0:-1,0]))
    bottom=np.arange(n*n,n*n+len(rim));cent=n*n+len(rim)
    v=np.vstack((v,np.column_stack((v[rim,:2],np.zeros(len(rim)))),[0,0,0])).astype('<f4')
    r2=np.roll(rim,-1);b2=np.roll(bottom,-1)
    f=np.concatenate([np.column_stack(t) for t in [(a,b,c),(a,c,d),(rim,bottom,b2),(rim,b2,r2),(bottom,np.full_like(bottom,cent),b2)]])
    dtype=np.dtype([('norm','<f4',3),('tri','<f4',(3,3)),('attr','<u2')])
    data=np.zeros(len(f),dtype)
    tri=v[f];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    data['tri']=tri
    data['norm']=normal/np.linalg.norm(normal,axis=1,keepdims=True)
    with path.open('wb') as fp:
        fp.write(b'Parallel-light freeform; dimensions mm'.ljust(80,b' '))
        fp.write(np.uint32(len(f)).tobytes());data.tofile(fp)
    # Reconstruct vertex indices from serialized float32 triples.
    read=np.fromfile(path,dtype=dtype,offset=84)['tri']
    verts,ids=np.unique(read.reshape(-1,3),axis=0,return_inverse=True)
    ids=ids.reshape(-1,3)
    edges=np.concatenate([ids[:,[0,1]],ids[:,[1,2]],ids[:,[2,0]]])
    counts=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)[1]
    key=lambda e:e[:,0].astype('int64')*len(verts)+e[:,1]
    assert (counts==2).all() and np.array_equal(np.sort(key(edges)),np.sort(key(edges[:,::-1])))
    assert len(verts)-len(counts)+len(f)==2
    volume=float(np.einsum('ij,ij->i',read[:,0],np.cross(read[:,1],read[:,2])).sum(dtype=np.float64)/6)
    assert volume>0 and np.linalg.norm(normal,axis=1).min()>0
    print(json.dumps(dict(file=path.name,faces=len(f),unique_vertices=len(verts),dimensions_mm=np.ptp(verts,axis=0).tolist(),volume_mm3=volume,edge_incidence_two=True,oriented=True,euler=2)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('height');p.add_argument('stl',type=Path);a=p.parse_args()
    export(np.load(a.height),a.stl)
