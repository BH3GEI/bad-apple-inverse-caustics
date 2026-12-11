"""Lengths in mm. Solve inverse Monge-Ampere on a mirrored square, then trace a uniform beam."""
import cupy as cp
from cupyx.scipy.ndimage import map_coordinates, gaussian_filter
import numpy as np

N=320
PITCH=80/N
DIST=600.
INDEX=1.5
M=2*N
fy,fx=cp.meshgrid(cp.fft.fftfreq(M)*2*np.pi, cp.fft.rfftfreq(M)*2*np.pi,indexing='ij')
norm=fx**2+fy**2
norm[0,0]=1
filters=cp.stack([(fx**2-fy**2)/norm,2*fx*fy/norm]).astype('f')
fx=fx.astype('f')
fy=fy.astype('f')
norm=norm.astype('f')
Y,X=cp.indices((N,N),dtype='f')
def mirror(a):
    b=cp.concatenate((a,a[:,::-1]),axis=1)
    return cp.concatenate((b,b[::-1]),axis=0)
def inv(a):
    return cp.fft.irfft2(a,s=(M,M),axes=(-2,-1))
def sample(a,y,x):
    return map_coordinates(a,cp.stack((y,x)),order=1,mode='nearest')
def design(mask):
    rho=cp.empty((N,N),dtype='f')
    field=.08+cp.asarray(mask,dtype='f')*.92
    rho[:]=(N-field.sum()/N)/(N-field.shape[0])
    rho[40:280]=field
    rho=mirror(gaussian_filter(rho,.85,mode='reflect'))
    lap=rho-1
    for _ in range(75):
        spectrum=cp.fft.rfft2(lap)
        a,b=inv(filters*spectrum)
        update=cp.sqrt(a*a+b*b+4*rho)-2
        lap=update-update.mean()
    pot=-cp.fft.rfft2(lap)/norm
    gx,gy,hxx,hyy,hxy=inv(cp.stack([1j*fx,1j*fy,-fx*fx,-fy*fy,-fx*fy])*pot)[:,:N,:N]
    x=X.copy()
    y=Y.copy()
    for _ in range(20):
        ex=x+sample(gx,y,x)-X
        ey=y+sample(gy,y,x)-Y
        a=1+sample(hxx,y,x)
        b=sample(hxy,y,x)
        d=1+sample(hyy,y,x)
        det=cp.maximum(a*d-b*b,.02)
        x,y=(cp.clip(x-.86*cp.clip((d*ex-b*ey)/det,-18,18),0,N-1),
             cp.clip(y-.86*cp.clip((a*ey-b*ex)/det,-18,18),0,N-1))
    dx,dy=(x-X)*PITCH,(y-Y)*PITCH
    raylen=cp.sqrt(dx*dx+dy*dy+DIST*DIST)
    denom=INDEX*raylen-DIST
    sx,sy=dx/denom,dy/denom
    def odd_extension(a,axis):
        v=mirror(a)
        if axis==1: v[:,N:]*=-1
        else: v[N:]*=-1
        return v
    z=inv(-1j*PITCH*(fx*cp.fft.rfft2(odd_extension(sx,1))+fy*cp.fft.rfft2(odd_extension(sy,0)))/norm)[:N,:N]
    return (z-z.min()).copy()
# The same interpolated optical surface supplies both height and analytic slopes.
trace_kernel=cp.RawKernel(r"""
extern "C" __global__ void trace(const float* z,float* wall,int n,int side,int ws,float pitch,float dist,float index){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=side*side)return;
 float x=(i%side+.5f)*n/side-.5f,y=(i/side+.5f)*n/side-.5f;
 int xx=floorf(x),yy=floorf(y);float wx[4],wy[4],ax[4],ay[4];
 for(int k=0;k<2;k++){
  float t=k?y-yy:x-xx,t2=t*t,t3=t2*t;
  float* w=k?wy:wx;float* a=k?ay:ax;
  w[0]=(-t+2*t2-t3)*.5f;w[1]=1+(-5*t2+3*t3)*.5f;
  w[2]=(t+4*t2-3*t3)*.5f;w[3]=(-t2+t3)*.5f;
  a[0]=(-1+4*t-3*t2)*.5f;a[1]=(-10*t+9*t2)*.5f;
  a[2]=(1+8*t-9*t2)*.5f;a[3]=(-2*t+3*t2)*.5f;
 }
 float h=0,p=0,q=0;
 for(int j=0;j<4;j++)for(int k=0;k<4;k++){
  int u=min(n-1,max(0,xx+k-1)),v=min(n-1,max(0,yy+j-1));
  float val=z[v*n+u];h+=val*wx[k]*wy[j];p+=val*ax[k]*wy[j];q+=val*wx[k]*ay[j];
 }
 p/=pitch;q/=pitch;float c=rsqrtf(1+p*p+q*q),rad=1-index*index*(1-c*c);
 if(rad<0)return;
 float d=(index*c-sqrtf(rad))*c,scale=(dist-h)*d/(index-d);
 float u=(x+.5f+scale*p/pitch)*ws/n-.5f,v=(y+.5f+scale*q/pitch)*ws/n-.5f;
 int a=floorf(u),b=floorf(v);
 for(int j=0;j<2;j++)for(int k=0;k<2;k++){
 int col=a+k,row=b+j;if(col>=0&&col<ws&&row>=0&&row<ws)
 atomicAdd(wall+row*ws+col,(k?u-a:1-u+a)*(j?v-b:1-v+b));}
}
""",'trace')
def trace(z):
    side,ws=3840,960
    wall=cp.zeros((ws,ws),dtype='f')
    trace_kernel(((side*side+255)//256,),(256,),(z,wall,np.int32(N),np.int32(side),np.int32(ws),np.float32(PITCH),np.float32(DIST),np.float32(INDEX)))
    return wall.get()*(ws/side)**2
