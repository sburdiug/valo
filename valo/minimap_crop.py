"""Map-shaped minimap inputs on the existing annotation coordinate canvas."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


def outer_map_mask(png, margin):
    if png.ndim!=3 or png.shape[2]!=4 or not isinstance(margin,int) or isinstance(margin,bool) or margin<0:
        raise ValueError('Expected BGRA map PNG and nonnegative integer margin')
    alpha=np.uint8(png[:,:,3]>=128)*255
    if not alpha.any():raise ValueError('Map PNG has no visible footprint')
    contours,_=cv2.findContours(alpha,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    filled=np.zeros_like(alpha);cv2.drawContours(filled,contours,-1,255,cv2.FILLED)
    return cv2.dilate(filled,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*margin+1,2*margin+1)))>0


@lru_cache(maxsize=32)
def map_crop_mask(name, height, width):
    if name not in {'abyss','ascent','bind','corrode','haven','lotus','split','summit','sunset'}:return None
    path=Path('data/reference/map_png/aligned')/f'{name}.png'
    png=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if png is None:raise FileNotFoundError(path)
    if png.shape[:2]!=(height,width):return None
    if png.ndim!=3 or png.shape[2]!=4:raise ValueError('Expected a BGRA map PNG')
    alpha=np.uint8(png[:,:,3]>=128)
    if not alpha.any():raise ValueError('Map PNG has no visible footprint')
    mask=cv2.dilate(alpha,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))>0
    mask.setflags(write=False)
    return mask


def shape_minimap(image, name):
    if image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8:
        raise ValueError('Expected uint8 BGR minimap')
    mask=map_crop_mask(name,*image.shape[:2])
    if mask is None:return image,None
    result=image.copy();result[~mask]=(70,70,70)
    return result,mask


def crop_png(image, mask):
    if mask is None:return image
    if mask.shape!=image.shape[:2]:raise ValueError('Crop mask dimensions differ')
    result=cv2.cvtColor(image,cv2.COLOR_BGR2BGRA)
    result[:,:,3]=mask.astype(np.uint8)*255
    return result
