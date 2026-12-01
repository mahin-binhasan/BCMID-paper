'''BCMID image cleaning, shared by the local QC run and the Colab notebook.

clean_mammogram : fix polarity (most BCMID mammograms are stored inverted, film-negative style),
                  drop film frame and burned-in markers, crop to the breast, put chest wall on the left.
clean_ultrasound: crop the scanner screenshot to the scan area and paint out coloured overlays
                  (calipers, typed annotations).
Both return (PIL.Image 'L', info dict) so every decision is logged.
'''
import numpy as np
import cv2
from PIL import Image
from scipy import ndimage as ndi

MG_WORK = 1024   # long side used to compute masks
MG_OUT = 1024    # long side of the saved mammogram
FRAME = 0.02     # edge band treated as film frame, as a fraction of each side


def _largest_component(mask):
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def _background_level(g):
    '''Median of a band just inside the frame: background dominates three of the four sides.'''
    h, w = g.shape
    a, b = int(FRAME * h) + 2, int(0.08 * h)
    c, d = int(FRAME * w) + 2, int(0.08 * w)
    band = np.concatenate([g[a:b].ravel(), g[h - b:h - a].ravel(), g[:, c:d].ravel(), g[:, w - d:w - c].ravel()])
    return float(np.median(band))


def clean_mammogram(path):
    full = np.asarray(Image.open(path).convert('L'))
    H, W = full.shape
    s = MG_WORK / max(H, W)
    g = cv2.resize(full, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)

    bg = _background_level(g)
    inverted = bg > 127
    if inverted:
        full, g = 255 - full, 255 - g
        bg = 255 - bg

    # breast mask: everything clearly above background, frame band zeroed, largest blob only
    h, w = g.shape
    blur = cv2.GaussianBlur(g, (5, 5), 0)
    otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = bg + max(8.0, 0.3 * (otsu - bg))
    mask = blur > thr
    fy, fx = int(FRAME * h) + 1, int(FRAME * w) + 1
    mask[:fy], mask[-fy:], mask[:, :fx], mask[:, -fx:] = False, False, False, False
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    mask = ndi.binary_fill_holes(_largest_component(mask))
    area = float(mask.mean())

    # chest wall on the left
    cols = mask.sum(0)
    flipped = cols[w // 2:].sum() > cols[:w // 2].sum()

    # apply mask at full resolution (slightly dilated so the skin line survives), then crop
    m_full = cv2.resize(cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)), (W, H),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
    out = np.where(m_full, full, 0).astype(np.uint8)
    ys, xs = np.nonzero(m_full)
    if len(ys):
        pad = int(0.01 * max(H, W))
        out = out[max(0, ys.min() - pad):ys.max() + pad + 1, max(0, xs.min() - pad):xs.max() + pad + 1]
    if flipped:
        out = out[:, ::-1]
    im = Image.fromarray(np.ascontiguousarray(out))
    im.thumbnail((MG_OUT, MG_OUT), Image.LANCZOS)
    info = {'background': round(bg if not inverted else 255 - bg, 1), 'inverted': bool(inverted),
            'flipped': bool(flipped), 'breast_area_frac': round(area, 3),
            'review': bool(60 < (bg if not inverted else 255 - bg) < 180 or area < 0.02 or area > 0.9)}
    return im, info


US_WINDOW = (100, 30, 870, 540)  # x0, y0, x1, y1 of the scan area on the 960x670 screen (rulers/panels outside)
US_MIN_BLOB = 0.01                # blobs smaller than this fraction of the window are text/icons
US_BLANK_TEXTURE = 5.0            # below this the frame has no tissue speckle (see clean_ultrasound)


def clean_ultrasound(path):
    rgb = np.asarray(Image.open(path).convert('RGB'))
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # scan area = union of large bright-ish blobs inside the scan window; a union (not the largest blob)
    # keeps scans split by dark cysts or shadowing in one piece
    wx0, wy0, wx1, wy1 = US_WINDOW
    m = np.zeros(g.shape, np.uint8)
    m[wy0:wy1, wx0:wx1] = cv2.medianBlur(g, 5)[wy0:wy1, wx0:wx1] > 12
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    lab, n = ndi.label(m)
    sizes = ndi.sum(m, lab, range(1, n + 1)) if n else np.array([])
    keep = [i + 1 for i, s in enumerate(sizes) if s > US_MIN_BLOB * (wx1 - wx0) * (wy1 - wy0)]
    m = np.isin(lab, keep)
    if not m.any():
        return Image.fromarray(g), {'crop': None, 'overlay_px': 0, 'scan_mean': 0.0, 'blank': True, 'review': True}
    # trim thin attachments via row/column occupancy profiles
    cols, rows = m.sum(0), m.sum(1)
    xs, ys = np.nonzero(cols > 0.2 * cols.max())[0], np.nonzero(rows > 0.2 * rows.max())[0]
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1

    # coloured overlays (calipers, yellow/cyan text): saturated pixels -> inpaint from surroundings
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    overlay = ((hsv[..., 1] > 60) & (hsv[..., 2] > 60)).astype(np.uint8)
    overlay = cv2.dilate(overlay, np.ones((3, 3), np.uint8))
    clean = cv2.inpaint(g, overlay, 3, cv2.INPAINT_TELEA) if overlay.any() else g
    crop = clean[y0:y1, x0:x1]
    frac = (y1 - y0) * (x1 - x0) / ((wx1 - wx0) * (wy1 - wy0))
    # probe off the skin: only horizontal reverberation bands, so every row is nearly uniform (no speckle).
    # 80th percentile of per-row std in the central columns: blank frames <= 2, faintest real scan ~8
    centre = g[y0:y1, x0:x1].astype(np.float32)[:, int(0.2 * (x1 - x0)):int(0.8 * (x1 - x0))]
    texture = float(np.percentile(centre.std(axis=1), 80))
    blank = bool(y1 - y0 < 150 or texture < US_BLANK_TEXTURE)
    info = {'crop': f'{x0},{y0},{x1},{y1}', 'overlay_px': int(overlay[y0:y1, x0:x1].sum()),
            'scan_mean': round(float(crop.mean()), 1), 'texture': round(texture, 2), 'blank': blank,
            'review': bool(blank or frac < 0.3)}
    return Image.fromarray(crop), info
