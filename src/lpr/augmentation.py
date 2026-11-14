"""Training-only, paired scene geometry and mild RGB appearance variation."""

from copy import deepcopy
import math
import random

import cv2
import numpy as np


def transform_points(points, matrix):
    points = np.asarray(points, dtype=np.float32)
    return (points @ matrix[:, :2].T + matrix[:, 2]).tolist()


def crop_scene(record, image, bounds):
    """Keep complete instances; clipped neighbors become ignored visible polygons."""
    x, y, right, bottom = map(int, bounds)
    out = deepcopy(record)
    width, height = right-x, bottom-y
    window = np.float32([[x,y],[right,y],[right,bottom],[x,bottom]])
    offset = np.float32([[1,0,-x],[0,1,-y]])
    objects, ignores = [], []
    for obj in out['objects']:
        points = np.asarray(obj['quad'], dtype=np.float32)
        complete = ((points >= [x,y]).all() and (points <= [right,bottom]).all())
        area, visible = cv2.intersectConvexConvex(points, window)
        if complete:
            obj['quad'] = transform_points(points, offset)
            objects.append(obj)
        elif area > 1 and visible is not None:
            ignores.append(transform_points(visible.reshape(-1,2), offset))
    for polygon in out.get('ignore_polygons', []):
        area, visible = cv2.intersectConvexConvex(np.float32(polygon), window)
        if area > 1 and visible is not None:
            ignores.append(transform_points(visible.reshape(-1,2), offset))
    out.update(objects=objects, ignore_polygons=ignores, width=width, height=height)
    return out, image[y:bottom, x:right].copy()


def plate_center_crop(record, image):
    candidates = [o for o in record['objects'] if not o.get('ignore_detection')]
    if not candidates:
        return record, image
    points = np.asarray(random.choice(candidates)['quad'])
    lo, hi = points.min(0), points.max(0)
    w, h = image.shape[1], image.shape[0]
    mode = random.random()
    factors = ((1.15,2.2,1.3,3.) if mode < .15 else
               (2.,5.,3.,8.) if mode < .65 else (5.,14.,8.,22.))
    cw = min(w, max(8, math.ceil((hi[0]-lo[0])*random.uniform(*factors[:2]))))
    ch = min(h, max(8, math.ceil((hi[1]-lo[1])*random.uniform(*factors[2:]))))
    xmin, xmax = max(0, math.ceil(hi[0]-cw)), min(w-cw, math.floor(lo[0]))
    ymin, ymax = max(0, math.ceil(hi[1]-ch)), min(h-ch, math.floor(lo[1]))
    if xmin > xmax or ymin > ymax:
        return record, image
    # Center on the chosen plate, with bounded random translation.
    x = round(np.clip((lo[0]+hi[0]-cw)/2+random.uniform(-.2,.2)*cw, xmin, xmax))
    y = round(np.clip((lo[1]+hi[1]-ch)/2+random.uniform(-.2,.2)*ch, ymin, ymax))
    return crop_scene(record, image, (x,y,x+cw,y+ch))


def rotate_scene(record, image, angle):
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w/2,h/2), angle, 1.)
    nw = math.ceil(abs(matrix[0,0])*w+abs(matrix[0,1])*h)
    nh = math.ceil(abs(matrix[1,0])*w+abs(matrix[1,1])*h)
    matrix[:,2] += [(nw-w)/2,(nh-h)/2]
    out = deepcopy(record)
    for obj in out['objects']:
        obj['quad'] = transform_points(obj['quad'], matrix)
    out['ignore_polygons'] = [transform_points(p,matrix) for p in out.get('ignore_polygons',[])]
    out.update(width=nw,height=nh)
    fill = tuple(int(v) for v in np.median(image.reshape(-1,3)[::max(1,w*h//4096)],axis=0))
    return out, cv2.warpAffine(image,matrix,(nw,nh),flags=cv2.INTER_LINEAR,borderValue=fill)


def augment_geometry(record, image, settings):
    if random.random() < settings.get('crop_probability', .6):
        record, image = plate_center_crop(record,image)
    if random.random() < settings.get('rotation_probability', .6):
        record, image = rotate_scene(record,image,random.uniform(-15.,15.))
    return record,image


def augment_rgb(image, settings):
    if random.random() < settings.get('color_probability', .8):
        gains = np.random.uniform(.8,1.2,(1,1,3))
        offsets = np.random.uniform(-10,10,(1,1,3))
        image = np.clip(image.astype(np.float32)*gains+offsets,0,255).astype(np.uint8)
        if random.random() < .35:
            gamma = random.uniform(.75,1.35)
            lut = np.clip((np.arange(256)/255.)**gamma*255,0,255).astype(np.uint8)
            image = cv2.LUT(image,lut)
    if random.random() < settings.get('degrade_probability', .15):
        # Mild degradation preserves fine character strokes; no erasing or flips.
        if random.random() < .5:
            image = np.clip(image.astype(np.float32)+np.random.normal(0,random.uniform(1,4),image.shape),0,255).astype(np.uint8)
        else:
            bgr = cv2.cvtColor(image,cv2.COLOR_RGB2BGR)
            ok, encoded = cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,random.randint(65,95)])
            if ok:
                image = cv2.cvtColor(cv2.imdecode(encoded,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    return image
