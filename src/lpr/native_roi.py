"""Native RGB perspective crops and a visual province classifier."""

from copy import deepcopy
import math

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def attach_native_context(outputs, targets, model_size, allow_file_fallback=False):
    oh, ow = model_size
    images, factors = [], []
    for target in targets:
        image = target.get('native_image')
        if image is None and allow_file_fallback:
            image = cv2.imread(target['image_path'])
            if image is None:
                raise ValueError('Cannot load native inference image')
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if image is None:
            raise ValueError('Native ROI model requires paired native RGB images')
        h, w = image.shape[:2]
        nh, nw = target['resized_size']
        images.append(image)
        factors.append([ow*w/nw, oh*h/nh])
    outputs['native_images'], outputs['native_factors'] = images, np.float32(factors)


def crop_native_regions(outputs, batch_ids, quads, size=(64,256)):
    """Map model-normalized predicted corners back to paired native image pixels."""
    h,w = size
    destination = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    ids = batch_ids.detach().cpu().tolist()
    corners = quads.detach().float().cpu().numpy()
    crops, masks = [], []
    for batch, quad in zip(ids,corners):
        image = outputs['native_images'][batch]
        native = np.float32(quad*outputs['native_factors'][batch])
        # Invalid predicted geometry receives a neutral empty region, never GT fallback.
        if not np.isfinite(native).all() or not cv2.isContourConvex(native) or abs(cv2.contourArea(native))<1:
            crops.append(np.zeros((h,w,3),np.uint8));masks.append(np.zeros((h,w),np.uint8));continue
        transform = cv2.getPerspectiveTransform(native,destination)
        crops.append(cv2.warpPerspective(image,transform,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT))
        mask_cache = outputs.setdefault('native_source_masks',{})
        if batch not in mask_cache:
            mask_cache[batch] = np.full(image.shape[:2],255,np.uint8)
        source_mask = mask_cache[batch]
        masks.append(cv2.warpPerspective(source_mask,transform,(w,h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT))
    if not crops:
        return np.empty((0,h,w,3),np.uint8),np.empty((0,h,w),np.uint8)
    return np.stack(crops),np.stack(masks)


class NativeEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.detail = deepcopy(backbone.detail[:6])
        self.projection = deepcopy(backbone.rec_proj)

    def forward(self, images):
        # Region count varies each step; avoid repeated cuDNN autotuning.
        with torch.backends.cudnn.flags(benchmark=False):
            if not self.training:
                return self.projection(self.detail(images))
            features=[]
            for part in images.split(64):
                count=len(part)
                if count<64:
                    part=torch.cat((part,part.new_zeros((64-count,*part.shape[1:]))))
                features.append(self.projection(self.detail(part))[:count])
            return torch.cat(features)


class ProvinceHead(nn.Module):
    def __init__(self, dim, classes):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(dim,64),nn.Tanh(),nn.Linear(64,1))
        self.classifier = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,classes))

    def forward(self, feature, valid, position):
        memory = feature.flatten(2).transpose(1,2) + position
        mask = valid.flatten(1).clone()
        mask[~mask.any(1),0] = True
        weights = self.attention(memory).squeeze(-1).float().masked_fill(~mask,-1e4).softmax(-1)
        return self.classifier((memory*weights[...,None]).sum(1))
