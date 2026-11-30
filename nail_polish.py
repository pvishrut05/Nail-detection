"""Per-nail polish shading and antialiasing contained within the detected edge."""
import cv2
import numpy as np

from nail_recolor import COLORS, FINISHES, lab_of


def srgb_to_linear(value):
    return np.where(value <= .04045, value/12.92, ((value+.055)/1.055)**2.4)


def linear_to_srgb(value):
    value = np.clip(value, 0, 1)
    return np.where(value <= .0031308, value*12.92, 1.055*value**(1/2.4)-.055)


def paint_nails(image, masks, bgr, gain=1.10, opacity=0.96):
    out = image.copy()
    target = lab_of(bgr)
    coverage = np.zeros(image.shape[:2], np.float32)
    for probability, persistence in masks:
        inside = np.uint8(probability >= 0.5)
        ys, xs = np.where(inside)
        if len(xs) < 12 or persistence <= 0:
            continue
        x0, x1 = max(0, xs.min()-3), min(image.shape[1], xs.max()+4)
        y0, y1 = max(0, ys.min()-3), min(image.shape[0], ys.max()+4)
        region = image[y0:y1, x0:x1]
        mask = inside[y0:y1, x0:x1]
        # Keep edge smoothing INSIDE the mask. Blurring the binary mask outward
        # was tinting the surrounding skin and making nails look like stickers.
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        edge_width = np.clip(np.sqrt(len(xs)) * 0.025, 0.8, 1.6)
        alpha = np.clip((distance - 0.35) / edge_width, 0, 1)
        alpha = np.minimum(alpha, np.clip((probability[y0:y1, x0:x1] - .5) / .15, 0, 1))
        alpha *= opacity * persistence
        # A duplicate/overlapping track must not apply a second coat or darken
        # the same pixel. The strongest available alpha owns each pixel.
        previous_alpha = coverage[y0:y1, x0:x1]
        replace = alpha > previous_alpha
        if not replace.any():
            continue
        lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB).astype(np.float32)
        light = lab[:, :, 0]
        core = mask > 0
        median = float(np.median(light[core]))
        # Separate broad surface shading from the bright reflection already in
        # the photograph. Do not synthesize a fixed oval gloss on every nail.
        sigma = max(1.0, np.sqrt(len(xs)) / 12)
        weight = mask.astype(np.float32)
        smooth = cv2.GaussianBlur(light * weight, (0, 0), sigma)
        smooth /= np.maximum(cv2.GaussianBlur(weight, (0, 0), sigma), 1e-5)
        shade = np.clip(smooth - median, -45, 45)
        specular = np.clip((light - smooth - 4) / 38, 0, 1)
        specular *= np.clip((light - median) / 25, 0, 1)
        # Broad real reflections were being treated as red diffuse shading.
        # Recover them only where the original nail is visibly brighter, never
        # by drawing an oval or manufacturing a highlight on a flat surface.
        shoulder, peak = np.percentile(light[core], [75, 98])
        broad = np.clip((light-shoulder)/max(18, peak-shoulder), 0, 1)
        broad *= np.clip((light-median-10)/25, 0, 1)
        specular = np.maximum(specular, .7*broad)
        gloss = np.clip((gain - 0.5) / 0.95, 0, 1)
        painted = lab.copy()
        texture = np.clip(light - smooth, -8, 8) * .25
        painted[:, :, 0] = np.clip(target[0] + shade * gain + texture + specular * (18 + 30 * gloss), 0, 255)
        neutral = specular * (0.25 + 0.6 * gloss)
        painted[:, :, 1] = target[1] * (1-neutral) + 128 * neutral
        painted[:, :, 2] = target[2] * (1-neutral) + 128 * neutral
        color = cv2.cvtColor(painted.astype(np.uint8), cv2.COLOR_LAB2BGR)
        reflection = (specular * gloss * .40)[:, :, None]
        source_light = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY).astype(np.float32)/255
        reflected_light = srgb_to_linear(source_light)[:, :, None]
        diffuse_light = srgb_to_linear(color.astype(np.float32)/255)
        color = np.uint8(255*linear_to_srgb(diffuse_light*(1-reflection)+reflected_light*reflection))
        a = alpha[:, :, None]
        painted_region = np.uint8(a * color + (1-a) * region)
        out[y0:y1, x0:x1][replace] = painted_region[replace]
        previous_alpha[replace] = alpha[replace]
    return out
