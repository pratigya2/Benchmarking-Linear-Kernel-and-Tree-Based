from PIL import Image
import glob, sys
src, prefix = sys.argv[1], sys.argv[2]
fs=sorted(glob.glob(f'{src}/slide*.png'))
W,H=800,450
for k in range(0,len(fs),6):
    grp=fs[k:k+6]
    sheet=Image.new('RGB',(W*2+6,H*3+12),'#666')
    for j,f in enumerate(grp):
        sheet.paste(Image.open(f).resize((W,H)),((j%2)*(W+6),(j//2)*(H+6)))
    sheet.save(f'{prefix}{k//6}.png')
print(len(fs))
