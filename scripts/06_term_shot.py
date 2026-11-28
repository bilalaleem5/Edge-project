"""Render real captured command output as a terminal-style PNG.  usage: 06_term_shot.py out.png "title" "$ cmd" textfile [maxcols]"""
import sys, textwrap
from PIL import Image, ImageDraw, ImageFont
out,title,cmd,tf=sys.argv[1:5]; cols=int(sys.argv[5]) if len(sys.argv)>5 else 112
FONT="/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"; FB="/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
f=ImageFont.truetype(FONT,15); fb=ImageFont.truetype(FB,15); ft=ImageFont.truetype(FB,13)
lines=[]
for raw in open(tf,errors="replace").read().rstrip("\n").split("\n"):
    raw=raw.replace("\t","    ")
    lines+=textwrap.wrap(raw,cols,replace_whitespace=False,drop_whitespace=False,subsequent_indent="  ") or [""]
cw=f.getlength("M"); lh=20; pad=16; bar=34
W=int(cols*cw+2*pad+10); H=bar+pad+lh*(len(lines)+2)+pad
im=Image.new("RGB",(W,H),(24,26,31)); d=ImageDraw.Draw(im)
d.rectangle([0,0,W,bar],fill=(46,50,58))
for i,c in enumerate([(255,95,86),(255,189,46),(39,201,63)]): d.ellipse([14+i*22,11,26+i*22,23],fill=c)
d.text((W/2-d.textlength(title,font=ft)/2,10),title,font=ft,fill=(200,204,212))
y=bar+pad; d.text((pad,y),"$ ",font=fb,fill=(98,209,128)); d.text((pad+2*cw,y),cmd.lstrip("$ ").strip(),font=fb,fill=(235,235,235)); y+=lh+4
for ln in lines:
    col=(220,223,228)
    if any(k in ln for k in ("VAL loss","Final estimate","Mean PPL","Mean    KLD","Same top p","wrote","saved","DONE")): col=(130,220,150)
    d.text((pad,y),ln,font=f,fill=col); y+=lh
im.save(out); print(out,im.size)
