"""Local contact sheets and hash inventory for existing scientific figures only."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from PIL import Image,ImageDraw,ImageFont


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('images');p.add_argument('output');p.add_argument('--prefix',default='contact');p.add_argument('--preserve-copy',action='store_true');a=p.parse_args()
    source=Path(a.images);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    pngs=sorted(source.rglob('*.png'));files=sorted([*pngs,*source.rglob('*.svg')]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    manifest={'images':str(source),'files':{p.relative_to(source).as_posix():sha(p) for p in files},'PNG_count':len(pngs),'SVG_count':sum(p.suffix=='.svg' for p in files),'inspection_mode':'Contact sheets plus separately selected full-size checks; contact-sheet creation itself is not visual inspection.'}
    if a.preserve_copy:
        for path in files:
            target=out/'preserved'/path.relative_to(source);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    font=ImageFont.load_default(size=15)
    for page in range((len(pngs)+17)//18):
        sheet=Image.new('RGB',(1800,2500),'#eeeeee');draw=ImageDraw.Draw(sheet)
        for j,path in enumerate(pngs[page*18:(page+1)*18]):
            col=j%3;row=j//3
            with Image.open(path) as item:
                image=item.convert('RGB');image.thumbnail((590,365));sheet.paste(image,(col*600+(590-image.width)//2,row*415+35))
            draw.text((col*600+5,row*415+5),f'{page*18+j+1:02d} {path.parent.name}/{path.name}',font=font,fill='black')
        sheet.save(out/f'{a.prefix}-{page+1}.png')
    (out/f'{a.prefix}-sha256.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'PNG_count':len(pngs),'SVG_count':manifest['SVG_count'],'contact_sheets':(len(pngs)+17)//18}))

if __name__=='__main__':main()
