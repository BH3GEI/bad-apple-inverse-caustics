from pathlib import Path
from PIL import Image
import argparse,zlib

p=argparse.ArgumentParser()
p.add_argument('directory',type=Path)
p.add_argument('start',type=int)
p.add_argument('count',type=int)
p.add_argument('output',type=Path)
a=p.parse_args()
result=bytearray()
for i in range(a.start,a.start+a.count):
    with Image.open(a.directory/f's_{i:04}.png') as img:
        mask=img.convert('L').resize((320,240),Image.Resampling.BOX)
        result.extend(mask.point(lambda x:x>127,'1').tobytes())
a.output.write_bytes(zlib.compress(result,9))
