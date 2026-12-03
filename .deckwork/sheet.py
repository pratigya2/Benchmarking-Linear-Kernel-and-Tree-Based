import sys, glob
from PIL import Image
files=sys.argv[2:]; out=sys.argv[1]
W=900
ims=[Image.open(f).convert('RGB') for f in files]
ims=[im.resize((W,int(im.height*W/im.width))) for im in ims]
cols=2; rows=[ims[i:i+cols] for i in range(0,len(ims),cols)]
H=sum(max(i.height for i in r) for r in rows)
sheet=Image.new('RGB',(W*cols+10,H+10*len(rows)),'#888')
y=0
for r in rows:
    for k,im in enumerate(r): sheet.paste(im,(k*(W+10),y))
    y+=max(i.height for i in r)+10
sheet.save(out)
