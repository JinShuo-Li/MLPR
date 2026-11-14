"""Procedural city-code O glyph supervision without relabeling source annotations."""

from functools import lru_cache
import random

import numpy as np
from PIL import Image,ImageDraw,ImageFont


def within_one_edit(a,b):
    if len(a)==len(b):
        return sum(x!=y for x,y in zip(a,b))<=1
    if abs(len(a)-len(b))!=1:
        return False
    short,long = (a,b) if len(a)<len(b) else (b,a)
    return any(short==long[:i]+long[i+1:] for i in range(len(long)))


@lru_cache(maxsize=1)
def fonts():
    path='data/audits/NotoSansCJKsc-Regular.otf'
    return ImageFont.truetype(path,72),ImageFont.truetype(path,82)


def render_city_o(province, reserved_identities):
    while True:
        suffix=''.join(random.choices('0123456789',k=5))
        text=province+'O'+suffix
        if suffix!='00000' and not any(within_one_edit(text,label) for label in reserved_identities):
            break
    image=Image.new('RGB',(440,140),(random.randint(5,25),random.randint(35,75),random.randint(120,190)))
    draw=ImageDraw.Draw(image);draw.rounded_rectangle((5,5,434,134),radius=8,outline='#eeeeee',width=3)
    chinese,latin=fonts()
    for index,char in enumerate(text):
        draw.text((43+58*index,70),char,font=chinese if index==0 else latin,fill='#f2f2ef',anchor='mm')
    return np.asarray(image).copy(),text
