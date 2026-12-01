"""Estimate plate background color from a rectified RGB crop."""

import cv2
import numpy as np


def plate_color(crop_rgb):
    if crop_rgb is None:
        return 'unknown'
    height, width = crop_rgb.shape[:2]
    if height < 12 or width < 24:
        return 'unknown'

    # Discard the frame and possible perspective padding before sampling the background.
    patch = crop_rgb[height // 8:height - height // 8, width // 12:width - width // 12]
    sample = cv2.resize(patch, (96, 24), interpolation=cv2.INTER_AREA)
    hue, saturation, value = cv2.split(cv2.cvtColor(sample, cv2.COLOR_RGB2HSV))
    chromatic = (saturation >= 48) & (value >= 42)
    shares = [(np.mean(chromatic & (hue >= low) & (hue <= high)), name)
              for name, low, high in (('blue', 90, 139), ('green', 36, 89), ('yellow', 14, 35))]
    (support, color), (runner_up, _), _ = sorted(shares, reverse=True)
    if support >= .30 and support - runner_up >= .10:
        return color
    if support >= .18 or np.mean(saturation >= 30) < .04:
        return 'unknown'

    bright = np.mean((saturation <= 65) & (value >= 108))
    dark = np.mean(value <= 76)
    if bright >= .51 and bright - dark >= .22:
        return 'white'
    if dark >= .48 and dark > bright and np.mean((saturation <= 76) & (value >= 145)) >= .10:
        return 'black'
    return 'unknown'
