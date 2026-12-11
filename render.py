import argparse, csv, os, subprocess, time, zlib
from pathlib import Path
import cv2
import numpy as np
from optics import design, trace, PITCH

def caption(img,s,x,y,size,color=(212,221,225),thick=2):
    cv2.putText(img,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,thick,cv2.LINE_AA)

def panel(idx,z,wall,loss):
    im=np.full((1080,1920,3),(24,21,19),np.uint8)
    caption(im,'INVERSE CAUSTICS',56,82,1.8,(239,238,231),3)
    caption(im,'BAD APPLE!!   /   OPTICAL STUDY 03',1118,77,1.03)
    cv2.line(im,(56,115),(1863,115),(82,90,89),2)
    caption(im,'01   SURFACE NORMALS',56,187,.95)
    caption(im,'02   REFRACTED LIGHT',752,187,.95)
    py,px=np.gradient(z,PITCH)
    # Fixed normal visualization gain. Channel order is BGR.
    normals=np.clip(np.stack((150+1000*px,133+850*py,114-850*px),-1),0,255).astype('uint8')
    im[243:865,56:678]=cv2.resize(normals,(622,622),interpolation=cv2.INTER_CUBIC)
    # Fixed display response, calibrated to 1 incident beam unit; the solver's target is absent here.
    lum=np.uint8(255*np.clip((wall[120:840]/1.08)**1.15,0,1))
    im[207:1029,752:1848]=cv2.cvtColor(cv2.resize(lum,(1096,822)),cv2.COLOR_GRAY2BGR)
    caption(im,'80 x 80 mm     n 1.500',56,925,.98)
    caption(im,'Wall 600 mm     PV %.0f um'%(z.max()*1000),56,970,.88)
    caption(im,'Flux err %.3f%%'%loss,56,1020,.90,(155,204,211))
    caption(im,'F%04d'%idx,480,1020,.90)
    return im

def main():
    p=argparse.ArgumentParser()
    p.add_argument('bits');p.add_argument('first',type=int);p.add_argument('output')
    args=p.parse_args()
    masks=np.unpackbits(np.frombuffer(zlib.decompress(Path(args.bits).read_bytes()),dtype=np.uint8)).reshape(-1,240,320)
    cv2.setNumThreads(2)
    out=Path(args.output);out.mkdir(exist_ok=True)
    pick=set(np.linspace(0,len(masks)-1,12).round().astype(int))
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-threads','4','-crf','18','-pix_fmt','yuv420p',str(out/'video.mp4')],stdin=subprocess.PIPE)
    thumbs=[]
    with (out/'metrics.csv').open('w',buffering=1) as fp:
        w=csv.writer(fp);w.writerow(['frame','optics_s','flux_err_pct','pv_um','corr','elapsed_s'])
        for j,mask in enumerate(masks):
            idx=args.first+j;t=time.monotonic()
            z=design(mask); wall=trace(z);z=z.get()
            optical=time.monotonic()-t
            loss=abs(wall.mean(dtype=np.float64)-1)*100
            region=cv2.resize(wall[120:840],(320,240),interpolation=cv2.INTER_AREA)
            corr=np.corrcoef(mask.ravel(),region.ravel())[0,1] if mask.std() else float('nan')
            im=panel(idx,z,wall,loss)
            proc.stdin.write(im.tobytes())
            if j in pick:thumbs.append(cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA))
            if idx in (300,1145,5750):np.save(out/f'h-{idx}.npy',z)
            w.writerow([idx,optical,loss,z.max()*1000,corr,time.monotonic()-t])
            if j%25==0: print(idx,optical,loss,corr,flush=True)
    proc.stdin.close()
    if proc.wait():raise RuntimeError('encoder failed')
    if len(thumbs)==12:cv2.imwrite(str(out/'sheet.jpg'),np.vstack([np.hstack(thumbs[i:i+3]) for i in range(0,12,3)]))
if __name__=='__main__':main()
