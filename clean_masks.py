"""Reconstruct the source caption rectangle before designing any optical surface."""
from pathlib import Path
import zlib,sys
import cv2
import numpy as np
def clean(raw):
    masks=np.unpackbits(np.frombuffer(zlib.decompress(raw),dtype='u1')).reshape(-1,240,320)
    damage=np.zeros((28,53),np.uint8)
    damage[1:22,2:47]=255
    for frame in masks:
        crop=frame[:28,:53]*255
        frame[:28,:53]=cv2.inpaint(crop,damage,3,cv2.INPAINT_NS)>127
    return zlib.compress(np.packbits(masks).tobytes(),9)
if __name__=='__main__':Path(sys.argv[2]).write_bytes(clean(Path(sys.argv[1]).read_bytes()))
