import os, sys, re, json, time, traceback, unicodedata
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

LANG_STYLES = {
    "Hinglish": (
        "Write in natural, punchy HINGLISH like an anime Hindi dub (e.g. 'Abe ruk ja!', 'Kya bakwas hai!', 'Mujhe pata tha!'). "
        "Use plain Latin (A-Z) letters ONLY. Keep sentences short and natural so they fit cleanly inside speech bubbles. "
        "Keep skill names, item names, and game stats in clean English."
    ),
    "Roman Hindi": "Write in ROMAN HINDI: natural Hindi written ONLY in plain Latin/English (A-Z) letters.",
    "Roman Urdu": "Write in ROMAN URDU: natural Urdu written ONLY in plain Latin/English (A-Z) letters.",
    "Urdu (script)": "Write in proper URDU script (Nastaliq/Arabic letters).",
    "Hindi (Devanagari)": "Write in proper HINDI using Devanagari script.",
}

def target_rules(target_lang: str) -> str:
    return LANG_STYLES.get(target_lang, f"Write in natural {target_lang}.")

_CHAR_MAP = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ",
    "\u200b": "", "\ufeff": "", "\u2022": "-",
}

def _sanitize_text(s: str, target_lang: str) -> str:
    if not isinstance(s, str):
        return ""
    if target_lang in ("Hindi (Devanagari)", "Urdu (script)"):
        return s.strip()
    for k, v in _CHAR_MAP.items():
        s = s.replace(k, v)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if 32 <= ord(ch) < 127 or ch in "\n\r\t")
    return re.sub(r"[ \t]+", " ", s).strip()

_BOOT = {}

def bootstrap(repo_dir: str, backend: str = "onnx"):
    if _BOOT.get("ok"):
        return
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    os.chdir(repo_dir)
    import logging
    logging.basicConfig(level=logging.WARNING)
    import app.account.auth.token_storage as ts
    ts.get_token = lambda *a, **k: None
    import onnxruntime as ort
    import modules.utils.device as dev
    if "CUDAExecutionProvider" in ort.get_available_providers():
        dev.get_providers = lambda device=None: (
            ["CPUExecutionProvider"] if str(device).lower() == "cpu"
            else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
    import modules.ocr.factory as ocrf
    import modules.translation.factory as trf
    ocrf.get_token = lambda *a, **k: None
    trf.get_token = lambda *a, **k: None
    ocrf.OCRFactory._DEFAULT_BACKEND = "onnx"
    _BOOT["ok"] = True

class _UI:
    @staticmethod
    def tr(s):
        return s

class HeadlessSettings:
    def __init__(self, cfg):
        self.cfg = cfg
        self.ui = _UI()

    def get_tool_selection(self, name):
        return {
            "detector": "RT-DETR-v2",
            "ocr": self.cfg["ocr_model"],
            "inpainter": self.cfg["inpainter"],
            "translator": "Custom",
        }.get(name)

    def is_gpu_enabled(self):
        return bool(self.cfg.get("use_gpu", False))

    def get_credentials(self, service=""):
        return {}

    def get_llm_settings(self):
        return {"extra_context": "", "image_input_enabled": False, "temperature": 0.3}

    def get_hd_strategy_settings(self):
        return {
            "strategy": self.cfg.get("hd_strategy", "Resize"),
            "resize_limit": int(self.cfg.get("resize_limit", 1600)),
            "crop_margin": 512,
            "crop_trigger_size": 512,
        }

    def is_logged_in(self):
        return True

class HeadlessMain:
    def __init__(self, settings):
        self.settings_page = settings
        self.lang_mapping = {}
        self.webtoon_mode = False
        self.blk_list = []

def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

def plan_chunks(img_rgb, ratio=2.5, trigger=2.6):
    h, w = img_rgb.shape[:2]
    if h <= w * trigger:
        return [(0, h)]
    target = int(w * ratio)
    gray = np.asarray(Image.fromarray(img_rgb).convert("L"), dtype=np.float32)
    sub = gray[:, :: max(1, w // 256)]
    dark_ratio = (sub < 210).mean(axis=1) * 180.0
    grad = np.abs(np.diff(sub, axis=0, prepend=sub[:1])).mean(axis=1) * 1.5
    busy = sub.std(axis=1) + (255.0 - sub.mean(axis=1)) * 0.25 + dark_ratio + grad
    k = 21
    busy = np.convolve(busy, np.ones(k) / k, mode="same")
    cuts, start = [], 0
    while h - start > target * 1.25:
        lo, hi = start + int(target * 0.6), start + target
        cut = lo + int(np.argmin(busy[lo:hi]))
        cuts.append((start, cut))
        start = cut
    cuts.append((start, h))
    return cuts

def _rel_lum(rgb) -> float:
    vals = []
    for c in rgb[:3]:
        s = float(np.clip(c, 0, 255)) / 255.0
        vals.append(s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4)
    return 0.2126 * vals[0] + 0.7152 * vals[1] + 0.0722 * vals[2]

def _contrast_ratio(c1, c2) -> float:
    l1, l2 = _rel_lum(c1), _rel_lum(c2)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)

def _hex_to_rgb(hx: str, default=(0, 0, 0)):
    if not isinstance(hx, str):
        return default
    h = hx.lstrip("#")
    if len(h) == 6:
        try:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        except Exception:
            return default
    return default

def _boost_color_for_dark_bg(rgb):
    """Brighten strongly tinted text (e.g. red/cyan on black hexagons) while keeping hue."""
    r, g, b = [float(x) for x in rgb[:3]]
    mx = max(r, g, b, 1.0)
    mn = min(r, g, b)
    sat = (mx - mn) / mx
    if sat >= 0.35:
        scale = 255.0 / mx
        nr = int(np.clip(r * scale + 35, 0, 255))
        ng = int(np.clip(g * scale + 35, 0, 255))
        nb = int(np.clip(b * scale + 35, 0, 255))
        return (nr, ng, nb)
    return (255, 255, 255)

def _sample_block_colors(img_rgb: np.ndarray, mask: np.ndarray, xyxy):
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in xyxy[:4]]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None, None
    patch = img_rgb[y1:y2, x1:x2]
    m_patch = mask[y1:y2, x1:x2]
    bg_px = patch[m_patch == 0]
    fg_px = patch[m_patch > 0]
    bg_col = np.median(bg_px.reshape(-1, 3), axis=0) if bg_px.size >= 15 else np.array([255, 255, 255])
    if fg_px.size >= 15:
        dists = np.linalg.norm(fg_px.reshape(-1, 3).astype(np.float32) - bg_col.astype(np.float32), axis=1)
        top = fg_px.reshape(-1, 3)[dists >= np.percentile(dists, 78)]
        fg_col = np.median(top, axis=0) if top.size >= 3 else np.array([0, 0, 0])
    else:
        fg_col = np.array([0, 0, 0]) if bg_col.mean() > 127 else np.array([255, 255, 255])
    return [int(c) for c in np.clip(fg_col, 0, 255)], [int(c) for c in np.clip(bg_col, 0, 255)]

def _dilate_mask(mask: np.ndarray, kernel_size: int = 13) -> np.ndarray:
    if mask is None or mask.size == 0 or kernel_size <= 0:
        return mask
    k = max(3, kernel_size if kernel_size % 2 == 1 else kernel_size + 1)
    m_img = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    m_dil = m_img.filter(ImageFilter.MaxFilter(k))
    return np.array(m_dil, dtype=np.uint8)

def _fast_flat_fill_and_mask(img: np.ndarray, mask: np.ndarray, blks, base_dilate: int = 13):
    """
    Fast-fill ONLY truly flat pure-white or pure-black bubbles (zero blotches on blue/gradient boxes).
    For translucent/colored/gradient system boxes, expand the mask slightly inside the box bbox
    so LaMa cleanly removes glowing halos without eating panel borders.
    """
    out = img.copy()
    rem_mask = mask.copy()
    h, w = img.shape[:2]

    for b in blks:
        try:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[:4]]
            pad = 8
            x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
            x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
            if x2 <= x1 or y2 <= y1:
                continue

            patch = out[y1:y2, x1:x2]
            m_patch = rem_mask[y1:y2, x1:x2]
            if not np.any(m_patch):
                continue

            bg_pixels = patch[m_patch == 0]
            if bg_pixels.size < 30:
                continue

            bg_flat = bg_pixels.reshape(-1, 3)
            med = np.median(bg_flat, axis=0)
            std = float(np.std(bg_flat, axis=0).mean())
            ch_spread = float(np.max(med) - np.min(med))

            # Truly flat near-white bubble
            is_flat_white = bool(np.all(med >= 232) and std < 15.0 and ch_spread < 12.0)
            # Truly flat near-black bubble (e.g. solid black hexagon dialogue bubbles)
            is_flat_black = bool(np.all(med <= 28) and std < 8.5 and ch_spread < 10.0)

            if is_flat_white:
                # Extra 2px safety wipe inside the white bubble so anti-aliased edge dust vanishes
                extra = _dilate_mask(m_patch, 5)
                fill_color = np.clip(med, 250, 255).astype(np.uint8)
                patch[extra > 0] = fill_color
                rem_mask[y1:y2, x1:x2][extra > 0] = 0
            elif is_flat_black:
                extra = _dilate_mask(m_patch, 5)
                fill_color = np.clip(med, 0, 18).astype(np.uint8)
                patch[extra > 0] = fill_color
                rem_mask[y1:y2, x1:x2][extra > 0] = 0
            else:
                # Colored/gradient/glowing box: send to LaMa with slight extra dilation clipped to bbox
                t_cls = getattr(b, "text_class", "text_bubble")
                if t_cls in ("text_free", "text_narration") or std >= 16.0 or ch_spread >= 18.0:
                    extra_k = min(7, max(3, (base_dilate // 3) | 1))
                    expanded = _dilate_mask(m_patch, extra_k)
                    rem_mask[y1:y2, x1:x2] = np.maximum(m_patch, expanded)
        except Exception:
            continue

    return out, rem_mask

def _feather_blend(orig: np.ndarray, inpainted: np.ndarray, mask: np.ndarray, radius: float = 2.0) -> np.ndarray:
    m_img = Image.fromarray((mask > 0).astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(radius=radius))
    alpha = (np.array(m_img, dtype=np.float32) / 255.0)[..., None]
    blended = inpainted.astype(np.float32) * alpha + orig.astype(np.float32) * (1.0 - alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)

def _wrap_rect(draw, text, font, max_w):
    words = text.split()
    if not words:
        return [""]
    lines, cur = [], words[0]
    for w in words[1:]:
        t = cur + " " + w
        if draw.textlength(t, font=font) <= max_w:
            cur = t
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    out = []
    for ln in lines:
        if draw.textlength(ln, font=font) <= max_w or len(ln) < 4:
            out.append(ln)
            continue
        piece = ""
        for ch in ln:
            if draw.textlength(piece + ch + "-", font=font) > max_w and piece:
                out.append(piece + "-")
                piece = ch
            else:
                piece += ch
        out.append(piece)
    return out

def _balance_lines(draw, lines, font, max_w):
    """Avoid lonely single short orphan words on the final line (scanlator-style balance)."""
    if len(lines) < 2:
        return lines
    out = list(lines)
    for i in range(len(out) - 1, 0, -1):
        cur_words = out[i].split()
        prev_words = out[i - 1].split()
        if len(cur_words) == 1 and len(prev_words) >= 3:
            cand_prev = " ".join(prev_words[:-1])
            cand_cur = prev_words[-1] + " " + out[i]
            if draw.textlength(cand_cur, font=font) <= max_w:
                cur_w_old = draw.textlength(out[i], font=font)
                prev_w_old = draw.textlength(out[i - 1], font=font)
                if cur_w_old < prev_w_old * 0.45:
                    out[i - 1] = cand_prev
                    out[i] = cand_cur
    return out

def _wrap_oval(draw, text, font, max_w):
    base_lines = _wrap_rect(draw, text, font, max_w)
    if len(base_lines) <= 2:
        return _balance_lines(draw, base_lines, font, max_w)
    words = text.split()
    if len(words) < 3:
        return base_lines
    n_lines = len(base_lines)
    widths = []
    for i in range(n_lines):
        pos = (i + 0.5) / n_lines
        factor = 0.72 + 0.28 * np.sin(pos * np.pi)
        widths.append(max_w * factor)

    lines, cur, li = [], words[0], 0
    for w in words[1:]:
        limit = widths[min(li, len(widths) - 1)]
        t = cur + " " + w
        if draw.textlength(t, font=font) <= limit:
            cur = t
        else:
            lines.append(cur)
            cur = w
            li += 1
    lines.append(cur)
    if len(lines) > n_lines + 1 or any(draw.textlength(l, font=font) > max_w for l in lines):
        return _balance_lines(draw, base_lines, font, max_w)
    return _balance_lines(draw, lines, font, max_w)

def _detect_style(blk, text: str):
    t_cls = blk.get("text_class", "text_bubble")
    orig_txt = (blk.get("text") or "").strip()
    if t_cls in ("text_free", "text_narration"):
        return "narration"
    if "!" in orig_txt or "!" in text or (len(orig_txt) >= 3 and orig_txt.isupper() and len(orig_txt.split()) <= 4):
        return "shouting"
    return "dialogue"

def _pick_style_font(style: str, cfg: dict) -> str:
    base_fp = cfg["font_path"]
    if style == "shouting":
        sf = cfg.get("shout_font_path")
        if sf and os.path.exists(sf):
            return sf
    elif style == "narration":
        nf = cfg.get("system_font_path")
        if nf and os.path.exists(nf):
            return nf
    return base_fp

def _fit(draw, text, font_path, w, h, max_fs, min_fs, spacing, stroke_ratio, layout, oval=True):
    hard_min = max(11, min(min_fs, 14))
    lo, hi, best = min_fs, max_fs, None
    wrap_fn = _wrap_oval if oval else _wrap_rect

    # Binary search in primary range [min_fs, max_fs]
    while lo <= hi:
        fs = (lo + hi) // 2
        est_stroke = int(round(fs * stroke_ratio)) if stroke_ratio > 0 else 0
        f = ImageFont.truetype(font_path, fs, layout_engine=layout)
        lines = wrap_fn(draw, text, f, w)
        lh = fs * spacing
        tw = max(draw.textlength(l, font=f) for l in lines) + 2 * est_stroke
        th = lh * len(lines) + 2 * est_stroke
        widest_word = max(draw.textlength(x, font=f) for x in text.split()) if text.split() else 0
        if th <= h and tw <= w + 2 and widest_word <= w:
            best = (fs, f, lines)
            lo = fs + 1
        else:
            hi = fs - 1

    if best is not None:
        return best

    # Graceful step-down for very tight boxes so text never overflows borders
    for fs in range(min_fs - 1, hard_min - 1, -1):
        est_stroke = int(round(fs * stroke_ratio)) if stroke_ratio > 0 else 0
        f = ImageFont.truetype(font_path, fs, layout_engine=layout)
        lines = _wrap_rect(draw, text, f, w)
        lh = fs * spacing
        tw = max(draw.textlength(l, font=f) for l in lines) + 2 * est_stroke
        th = lh * len(lines) + 2 * est_stroke
        if th <= h and tw <= w + 2:
            return (fs, f, lines)

    f = ImageFont.truetype(font_path, hard_min, layout_engine=layout)
    return (hard_min, f, _wrap_rect(draw, text, f, w))

def _resolve_colors_and_stroke(blk, style: str, fs: int, cfg: dict):
    bg_col = blk.get("bg_color")
    color = _hex_to_rgb(cfg.get("font_color", "#000000"), (0, 0, 0))
    if cfg.get("auto_color") and blk.get("font_color"):
        fc = blk["font_color"]
        if isinstance(fc, (tuple, list)) and len(fc) >= 3:
            color = (int(fc[0]), int(fc[1]), int(fc[2]))

    outline_on = bool(cfg.get("outline", True))
    base_ow = int(cfg.get("outline_width", 1)) if outline_on else 0
    prop_stroke = max(1, min(4, int(round(fs * 0.065)))) if outline_on else 0

    if isinstance(bg_col, (tuple, list)) and len(bg_col) >= 3:
        bg_rgb = (int(bg_col[0]), int(bg_col[1]), int(bg_col[2]))
        bg_lum_255 = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
        ratio = _contrast_ratio(color, bg_rgb)

        if bg_lum_255 >= 200:
            # Clean light/white speech bubble
            if ratio < 3.6:
                color = (15, 15, 15)
            outline_color = (255, 255, 255)
            stroke = 0 if (bg_lum_255 >= 220 and style != "shouting") else (1 if style == "shouting" else 0)
        elif bg_lum_255 <= 85:
            # Dark / black hexagon or dark system box
            if ratio < 4.5:
                boosted = _boost_color_for_dark_bg(color)
                color = boosted if _contrast_ratio(boosted, bg_rgb) >= 4.5 else (255, 255, 255)
            outline_color = (0, 0, 0)
            # Solid flat dark bubbles need zero stroke; glowing/translucent dark boxes get crisp thin dark outline
            stroke = 0 if (bg_lum_255 <= 35 and style != "shouting") else min(2, max(base_ow, 1))
        else:
            # Mid-tone / blue hologram / art background
            if ratio < 4.5:
                c_white = _contrast_ratio((255, 255, 255), bg_rgb)
                c_dark = _contrast_ratio((15, 15, 15), bg_rgb)
                color = (255, 255, 255) if c_white >= c_dark else (15, 15, 15)
            fg_lum = _rel_lum(color)
            outline_color = (0, 0, 0) if fg_lum >= 0.35 else (255, 255, 255)
            stroke = max(base_ow, prop_stroke)
    else:
        fg_lum = _rel_lum(color)
        outline_color = (0, 0, 0) if fg_lum >= 0.35 else (255, 255, 255)
        stroke = max(base_ow, prop_stroke) if style == "shouting" else base_ow

    return color, outline_color, stroke

def render_block_meta(img_rgb, blocks_meta, cfg):
    im = Image.fromarray(img_rgb).convert("RGB")
    img_w, img_h = im.size
    draw = ImageDraw.Draw(im)
    layout = ImageFont.Layout.RAQM if (cfg.get("use_raqm") and ImageFont.core.HAVE_RAQM) else ImageFont.Layout.BASIC
    base_spacing = float(cfg.get("line_spacing", 1.12))
    target_lang = cfg.get("target_lang", "Hinglish")

    # Resolution-aware font sizing (consistent visual look across 720px, 1080px, 1600px, 2048px)
    scale = float(np.clip(img_w / 1080.0, 0.72, 1.75))
    raw_max_fs = int(cfg.get("max_font_size", 52))
    raw_min_fs = int(cfg.get("min_font_size", 18))
    cfg_max_fs = int(np.clip(round(raw_max_fs * scale), 30, 74))
    min_fs = int(np.clip(round(raw_min_fs * scale), 13, 24))
    edge_margin = max(6, int(round(img_w * 0.01)))

    for blk in blocks_meta:
        text = _sanitize_text(blk.get("translation") or "", target_lang)
        if len(text) < 2 and not text.isalnum():
            continue
        style = _detect_style(blk, text)
        # Smart casing: UPPERCASE for dialogue/shouting bubbles; mixed case for narration/system boxes
        if cfg.get("upper_case") and style != "narration":
            text = text.upper()

        ox1, oy1, ox2, oy2 = [int(v) for v in blk["xyxy"][:4]]
        orig_cx, orig_cy = (ox1 + ox2) / 2.0, (oy1 + oy2) / 2.0
        x1, y1, x2, y2 = ox1, oy1, ox2, oy2
        b_xyxy = blk.get("bubble_xyxy")
        use_oval = (style != "narration")
        has_bubble = False

        if cfg.get("use_bubble_area", True) and b_xyxy is not None and blk.get("text_class") == "text_bubble":
            bx1, by1, bx2, by2 = [int(v) for v in b_xyxy[:4]]
            bw, bh = bx2 - bx1, by2 - by1
            ix, iy = max(6, int(bw * 0.13)), max(6, int(bh * 0.13))
            cx1, cy1, cx2, cy2 = bx1 + ix, by1 + iy, bx2 - ix, by2 - iy
            if (cx2 - cx1) > 28 and (cy2 - cy1) > 28:
                x1, y1, x2, y2 = cx1, cy1, cx2, cy2
                has_bubble = True

        # Clamp render box inside image bounds
        x1, y1 = max(edge_margin, x1), max(edge_margin, y1)
        x2, y2 = min(img_w - edge_margin, x2), min(img_h - edge_margin, y2)
        w, h = max(14, x2 - x1), max(14, y2 - y1)
        pad_x = max(2, int(w * 0.04))
        pad_y = max(2, int(h * 0.04))
        rx1, ry1 = x1 + pad_x, y1 + pad_y
        rw, rh = max(10, w - 2 * pad_x), max(10, h - 2 * pad_y)

        # Favor bubble center strongly so missed/shifted OCR lines still stay centered cleanly
        if has_bubble:
            anchor_cx = 0.35 * orig_cx + 0.65 * (rx1 + rw / 2.0)
            anchor_cy = 0.35 * orig_cy + 0.65 * (ry1 + rh / 2.0)
        else:
            anchor_cx = 0.70 * orig_cx + 0.30 * (rx1 + rw / 2.0)
            anchor_cy = 0.70 * orig_cy + 0.30 * (ry1 + rh / 2.0)

        # Intelligent target_max so big bubbles never get tiny text
        orig_lh = blk.get("orig_line_height")
        orig_target = int(orig_lh * (1.35 if style == "shouting" else 1.22)) if (orig_lh and orig_lh > 8) else int(min_fs * 1.6)
        if has_bubble:
            bubble_cap = int(min(cfg_max_fs, max(min_fs + 6, rh * 0.36)))
            target_max = int(np.clip(max(orig_target, bubble_cap), min_fs + 4, cfg_max_fs))
        else:
            box_cap = int(min(cfg_max_fs, max(min_fs + 4, rh * 0.34)))
            target_max = int(np.clip(max(orig_target, box_cap), min_fs + 2, cfg_max_fs))

        # Avoid absurdly giant single-word letters in small bubbles
        target_max = min(target_max, max(min_fs, int(min(rw, rh) * 0.58)))

        font_path = _pick_style_font(style, cfg)
        spacing = 1.08 if style == "narration" else base_spacing

        # Determine if outline should reserve space during fit
        bg_col = blk.get("bg_color")
        est_stroke_ratio = 0.0
        if cfg.get("outline", True):
            if isinstance(bg_col, (tuple, list)) and len(bg_col) >= 3:
                bgl = 0.299 * bg_col[0] + 0.587 * bg_col[1] + 0.114 * bg_col[2]
                if not (bgl >= 220 or bgl <= 35) or style == "shouting":
                    est_stroke_ratio = 0.065
            else:
                est_stroke_ratio = 0.05

        fs, font, lines = _fit(
            draw, text, font_path, rw, rh,
            target_max, min_fs, spacing, est_stroke_ratio, layout, oval=use_oval
        )

        color, outline_color, stroke = _resolve_colors_and_stroke(blk, style, fs, cfg)

        lh = fs * spacing
        line_heights = []
        max_lw = 0.0
        for ln in lines:
            lw = draw.textlength(ln, font=font)
            if lw > max_lw:
                max_lw = lw
            try:
                bb = draw.textbbox((0, 0), ln, font=font, stroke_width=stroke)
                line_heights.append(bb[3] - bb[1])
            except Exception:
                line_heights.append(fs)
        total_h = lh * (len(lines) - 1) + (line_heights[-1] if line_heights else fs)

        angle = float(blk.get("angle") or 0.0)
        if abs(angle) >= 1.5:
            pad = max(12, stroke * 3 + 8)
            cw = int(max_lw) + 2 * pad
            ch = int(total_h) + 2 * pad
            txt_layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            tdraw = ImageDraw.Draw(txt_layer)
            ty = float(pad)
            fill_rgba = (*color, 255)
            stroke_rgba = (*outline_color, 255)
            for ln in lines:
                lw = tdraw.textlength(ln, font=font)
                tx = (cw - lw) / 2.0
                tdraw.text((tx, ty), ln, font=font, fill=fill_rgba, stroke_width=stroke, stroke_fill=stroke_rgba)
                ty += lh
            rotated = txt_layer.rotate(-angle, resample=Image.BICUBIC, expand=True)
            px = int(round(anchor_cx - rotated.width / 2.0))
            py = int(round(anchor_cy - rotated.height / 2.0))
            # Clamp inside image borders
            if rotated.width <= img_w - 2 * edge_margin:
                px = max(edge_margin, min(img_w - edge_margin - rotated.width, px))
            if rotated.height <= img_h - 2 * edge_margin:
                py = max(edge_margin, min(img_h - edge_margin - rotated.height, py))
            im.paste(rotated, (px, py), rotated)
        else:
            # Clamp anchor so no line clips past image edges
            half_w = max_lw / 2.0 + stroke
            if half_w * 2 <= img_w - 2 * edge_margin:
                anchor_cx = max(edge_margin + half_w, min(img_w - edge_margin - half_w, anchor_cx))
            y = anchor_cy - total_h / 2.0
            if total_h + 2 * stroke <= img_h - 2 * edge_margin:
                y = max(edge_margin + stroke, min(img_h - edge_margin - total_h - stroke, y))
            for ln in lines:
                lw = draw.textlength(ln, font=font)
                x = anchor_cx - lw / 2.0
                draw.text((x, y), ln, font=font, fill=color, stroke_width=stroke, stroke_fill=outline_color)
                y += lh
    return np.array(im)

def _save(arr, dst, cfg):
    pim = Image.fromarray(arr)
    ext = os.path.splitext(dst)[1].lower()
    if ext in (".jpg", ".jpeg", ".webp"):
        pim.save(dst, quality=int(cfg.get("jpg_quality", 95)))
    else:
        pim.save(dst)

def _estimate_line_height(blk) -> float:
    x1, y1, x2, y2 = [float(v) for v in blk.xyxy[:4]]
    bh = max(10.0, y2 - y1)
    txt = (blk.text or "").strip()
    lines = max(1, txt.count("\n") + 1)
    if lines == 1 and len(txt) > 18:
        bw = max(10.0, x2 - x1)
        est_lines = max(1, int(round((bh / bw) * 2.2)))
        lines = min(est_lines, 5)
    return bh / lines

def _extract_angle(blk) -> float:
    ang = getattr(blk, "angle", None)
    if ang is not None:
        try:
            a = float(ang)
            if 0.5 < abs(a) < 89.5:
                return round(a, 1)
            if 0 < abs(a) <= 1.57:
                deg = float(np.degrees(a))
                if 1.0 < abs(deg) < 89.0:
                    return round(deg, 1)
        except Exception:
            pass
    lines = getattr(blk, "lines", None)
    if lines is not None:
        try:
            pts = np.asarray(lines[0], dtype=np.float32)
            if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
                dx = float(pts[1, 0] - pts[0, 0])
                dy = float(pts[1, 1] - pts[0, 1])
                if abs(dx) > 5:
                    deg = float(np.degrees(np.arctan2(dy, dx)))
                    if 1.5 < abs(deg) < 45.0:
                        return round(deg, 1)
        except Exception:
            pass
    return 0.0

def _serialize_blocks(blks, sampled_colors):
    meta = []
    for idx, b in enumerate(blks):
        fg_c, bg_c = sampled_colors[idx] if idx < len(sampled_colors) else (None, None)
        if fg_c is None:
            fc = getattr(b, "font_color", None)
            fg_c = [int(c) for c in fc[:3]] if isinstance(fc, (tuple, list)) and len(fc) >= 3 else None
        b_xyxy = getattr(b, "bubble_xyxy", None)
        if b_xyxy is not None:
            b_xyxy = [int(v) for v in b_xyxy[:4]]
        meta.append({
            "text": b.text,
            "xyxy": [int(v) for v in b.xyxy[:4]],
            "bubble_xyxy": b_xyxy,
            "text_class": getattr(b, "text_class", "text_bubble"),
            "font_color": fg_c,
            "bg_color": bg_c,
            "orig_line_height": round(_estimate_line_height(b), 1),
            "angle": _extract_angle(b),
            "translation": "",
        })
    return meta

class ExtractPipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.skip_inpaint = bool(cfg.get("skip_inpaint", False))
        bootstrap(cfg["repo_dir"], cfg.get("backend", "onnx"))
        from modules.detection.factory import DetectionEngineFactory
        from modules.ocr.processor import OCRProcessor
        from modules.utils.pipeline_config import get_config
        from modules.utils.image_utils import generate_mask
        from modules.utils.textblock import sort_blk_list
        from modules.rendering.render import get_best_render_area
        from modules.detection.script_detection import ScriptDetector
        import imkit as imk

        self.imk = imk
        self.settings = HeadlessSettings(cfg)
        self.main = HeadlessMain(self.settings)
        t = time.time()
        lbl = "RT-DETR-v2 + OCR (GPU fast-skip LaMa)" if self.skip_inpaint else "RT-DETR-v2 + OCR + LaMa"
        print(f"[ct-pass1] loading {lbl}...", flush=True)
        self.detector = DetectionEngineFactory.create_engine(self.settings, "RT-DETR-v2", cfg.get("backend", "onnx"))
        self.ocr = OCRProcessor()
        self.ocr.initialize(self.main, cfg["source_lang"])
        if not self.skip_inpaint:
            from pipeline.inpainting import InpaintingHandler, call_inpaint_image
            self.inpainter = InpaintingHandler(self.main)
            self.call_inpaint = call_inpaint_image
        else:
            self.inpainter = None
            self.call_inpaint = None
        self.get_config = get_config
        self.generate_mask = generate_mask
        self.sort_blk_list = sort_blk_list
        self.best_area = get_best_render_area
        self.script_detector = ScriptDetector() if cfg["source_lang"] == "Auto" else None
        print(f"[ct-pass1] models ready in {time.time()-t:.1f}s", flush=True)

    def extract_chunk(self, img):
        blks = self.detector.detect(img)
        if not blks:
            return img, []
        if self.script_detector:
            self.script_detector.annotate_blocks(img, blks)
        self.ocr.process(img, blks)
        blks = self.sort_blk_list(blks, self.cfg["source_lang"] == "Japanese")
        blks = [b for b in blks if b.text and any(ch.isalnum() for ch in b.text)]
        if not blks:
            return img, []

        raw_mask = self.generate_mask(img, blks)
        sampled_colors = [_sample_block_colors(img, raw_mask, b.xyxy) for b in blks]

        if self.skip_inpaint:
            # GPU Mode: skip CPU LaMa completely — clean images come from /useclean
            self.best_area(blks, img, img)
            return img, _serialize_blocks(blks, sampled_colors)

        dilate_k = int(self.cfg.get("mask_dilate", 13))
        mask = _dilate_mask(raw_mask, kernel_size=dilate_k)
        pre_clean, rem_mask = _fast_flat_fill_and_mask(img, mask, blks, base_dilate=dilate_k)

        if np.any(rem_mask):
            inpainted = self.call_inpaint(
                self.inpainter, pre_clean, rem_mask,
                self.get_config(self.settings), blk_list=blks
            )
            inpainted = self.imk.convert_scale_abs(inpainted)
            clean = _feather_blend(pre_clean, inpainted, rem_mask, radius=2.0)
        else:
            clean = pre_clean

        self.best_area(blks, img, clean)
        return clean, _serialize_blocks(blks, sampled_colors)

    def extract_page(self, img):
        if not self.cfg.get("split_strips", True):
            clean, meta = self.extract_chunk(img)
            return [{"clean": clean, "blocks": meta}]
        chunks = plan_chunks(img, float(self.cfg.get("chunk_ratio", 2.5)))
        results = []
        for (y0, y1) in chunks:
            clean, meta = self.extract_chunk(np.ascontiguousarray(img[y0:y1]))
            results.append({"clean": clean, "blocks": meta})
        return results

def run_extract(cfg, in_dir, work_dir, json_out):
    Image.MAX_IMAGE_PIXELS = None
    files = sorted([f for f in os.listdir(in_dir) if f.lower().endswith(IMG_EXT)], key=natural_key)
    if not files:
        print("[ct-pass1] no images found", flush=True)
        return 2
    os.makedirs(work_dir, exist_ok=True)
    clean_dir = os.path.join(work_dir, "clean_chunks")
    os.makedirs(clean_dir, exist_ok=True)

    try:
        pipe = ExtractPipeline(cfg)
    except Exception as e:
        traceback.print_exc()
        print(f"[ct-pass1] INIT FAILED: {e}", flush=True)
        return 5

    target_lang = cfg.get("target_lang", "Hinglish")
    extra_rules = cfg.get("extra_rules", "")
    payload = {
        "_instructions": (
            f"Translate every value in 'pages' from {cfg.get('source_lang', 'English')} into natural {target_lang}. "
            f"{target_rules(target_lang)} {extra_rules} "
            f"Keep all page filenames and block IDs (e.g. 'b0', 'b1') EXACTLY the same. "
            f"Do NOT remove or modify '_meta'. Return ONLY valid JSON."
        ),
        "_meta": {
            "target_lang": target_lang,
            "total_pages": len(files),
        },
        "pages": {}
    }

    manifest = {"files": []}
    total_blocks = 0
    skip_inpaint = bool(cfg.get("skip_inpaint", False))

    for i, rel in enumerate(files, 1):
        t0 = time.time()
        p = os.path.join(in_dir, rel)
        try:
            img = pipe.imk.read_image(p)
            if img.ndim == 2:
                img = np.stack([img] * 3, -1)
            img = img[..., :3]
            chunks = pipe.extract_page(img)
        except Exception as e:
            print(f"[ct-pass1] ERROR on {rel}: {e}", flush=True)
            with Image.open(p) as fallback_im:
                img = np.array(fallback_im.convert("RGB"))
            chunks = [{"clean": img, "blocks": []}]

        page_dict = {}
        chunk_records = []
        b_idx = 0

        for ci, ch in enumerate(chunks):
            c_arr = ch["clean"]
            c_h, c_w = c_arr.shape[:2]
            c_name = f"p{i:04d}_c{ci:02d}.jpg"
            c_path = os.path.join(clean_dir, c_name)
            # In GPU skip_inpaint mode save lightweight ref JPEG just for chunk sizes
            q_save = 60 if skip_inpaint else 94
            Image.fromarray(c_arr).save(c_path, "JPEG", quality=q_save, optimize=False)
            b_records = []
            for blk in ch["blocks"]:
                bid = f"b{b_idx}"
                b_idx += 1
                page_dict[bid] = blk["text"]
                blk_copy = dict(blk)
                blk_copy["id"] = bid
                b_records.append(blk_copy)
            chunk_records.append({
                "clean_file": c_name,
                "width": int(c_w),
                "height": int(c_h),
                "blocks": b_records,
            })

        payload["pages"][rel] = page_dict
        manifest["files"].append({"filename": rel, "chunks": chunk_records})
        total_blocks += b_idx
        print(f"[ct-pass1] {i}/{len(files)} {rel} | {time.time()-t0:.1f}s | blocks:{b_idx}", flush=True)

    payload["_meta"]["total_blocks"] = total_blocks
    with open(os.path.join(work_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[ct-pass1] DONE! {len(files)} pages, {total_blocks} blocks -> {json_out}", flush=True)
    return 0

def _scale_box(box, sx: float, sy: float, y_offset: int):
    return [
        int(round(box[0] * sx)),
        int(round((box[1] + y_offset) * sy)),
        int(round(box[2] * sx)),
        int(round((box[3] + y_offset) * sy)),
    ]

def run_render(cfg, work_dir, out_dir, json_in, report_path=None, clean_dir_override=None):
    Image.MAX_IMAGE_PIXELS = None
    manifest_path = os.path.join(work_dir, "manifest.json")
    clean_dir = os.path.join(work_dir, "clean_chunks")
    if not os.path.exists(manifest_path):
        print("[ct-pass2] manifest.json missing in work_dir", flush=True)
        return 2

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(json_in, "r", encoding="utf-8") as f:
        tr_data = json.load(f)

    pages_tr = tr_data.get("pages", tr_data)
    os.makedirs(out_dir, exist_ok=True)
    rendered = 0
    fails = []
    total_files = len(manifest["files"])

    print(f"[ct-pass2] Fonts | main:{cfg.get('font_path')} | shout:{cfg.get('shout_font_path')} | sys:{cfg.get('system_font_path')}", flush=True)
    if clean_dir_override and os.path.isdir(clean_dir_override):
        print(f"[ct-pass2] Using EXTERNAL CLEAN IMAGES from: {clean_dir_override}", flush=True)

    for idx_f, rec in enumerate(manifest["files"], 1):
        rel = rec["filename"]
        dst = os.path.join(out_dir, rel)
        page_map = pages_tr.get(rel, {})
        try:
            ext_img_path = os.path.join(clean_dir_override, rel) if clean_dir_override else None
            if ext_img_path and os.path.exists(ext_img_path):
                with Image.open(ext_img_path) as eim:
                    full_clean = np.array(eim.convert("RGB"))
                ext_h, ext_w = full_clean.shape[:2]

                # Calculate reference full page size for resolution-mismatch scaling
                ref_w = 0
                ref_h = 0
                ch_heights = []
                for ch in rec["chunks"]:
                    cw = ch.get("width")
                    ch_val = ch.get("height")
                    if not (cw and ch_val):
                        c_path = os.path.join(clean_dir, ch["clean_file"])
                        if os.path.exists(c_path):
                            with Image.open(c_path) as cim:
                                cw, ch_val = cim.size
                        else:
                            cw, ch_val = ext_w, 0
                    ref_w = max(ref_w, int(cw))
                    ref_h += int(ch_val)
                    ch_heights.append(int(ch_val))

                sx = (ext_w / ref_w) if ref_w > 0 else 1.0
                sy = (ext_h / ref_h) if ref_h > 0 else 1.0

                all_blocks = []
                y_offset = 0
                for ch, ch_val in zip(rec["chunks"], ch_heights):
                    for blk in ch["blocks"]:
                        b_copy = dict(blk)
                        b_copy["xyxy"] = _scale_box(b_copy["xyxy"], sx, sy, y_offset)
                        if b_copy.get("bubble_xyxy"):
                            b_copy["bubble_xyxy"] = _scale_box(b_copy["bubble_xyxy"], sx, sy, y_offset)
                        if b_copy.get("orig_line_height"):
                            b_copy["orig_line_height"] = round(float(b_copy["orig_line_height"]) * sy, 1)
                        bid = b_copy["id"]
                        if isinstance(page_map, dict):
                            b_copy["translation"] = str(page_map.get(bid, b_copy["text"]))
                        all_blocks.append(b_copy)
                    y_offset += ch_val
                final_img = render_block_meta(full_clean, all_blocks, cfg)
            else:
                outs = []
                for ch in rec["chunks"]:
                    c_path = os.path.join(clean_dir, ch["clean_file"])
                    with Image.open(c_path) as cim:
                        c_img = np.array(cim.convert("RGB"))
                    blocks = [dict(b) for b in ch["blocks"]]
                    for blk in blocks:
                        bid = blk["id"]
                        if isinstance(page_map, dict):
                            blk["translation"] = str(page_map.get(bid, blk["text"]))
                    outs.append(render_block_meta(c_img, blocks, cfg))
                final_img = outs[0] if len(outs) == 1 else np.concatenate(outs, axis=0)

            _save(final_img, dst, cfg)
            rendered += 1
            print(f"[ct-pass2] {idx_f}/{total_files} rendered {rel}", flush=True)
        except Exception as e:
            fails.append((rel, str(e)[:300]))
            print(f"[ct-pass2] ERROR rendering {rel}: {e}", flush=True)

    if report_path:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump({"pages": total_files, "rendered": rendered, "failed": fails}, f, ensure_ascii=False)
    print(f"[ct-pass2] DONE! Rendered {rendered}/{total_files} pages.", flush=True)
    return 0

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["extract", "render"], required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--json-in", default=None)
    ap.add_argument("--clean-dir", default=None)
    ap.add_argument("--report", default=None)
    a = ap.parse_args()

    with open(a.config, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["repo_dir"] = os.path.abspath(a.repo)

    import warnings, logging
    warnings.filterwarnings("ignore")
    logging.getLogger().setLevel(logging.ERROR)

    if a.mode == "extract":
        sys.exit(run_extract(cfg, os.path.abspath(a.input), os.path.abspath(a.output), os.path.abspath(a.json_out)))
    else:
        sys.exit(run_render(
            cfg, os.path.abspath(a.input), os.path.abspath(a.output), os.path.abspath(a.json_in),
            os.path.abspath(a.report) if a.report else None,
            os.path.abspath(a.clean_dir) if a.clean_dir else None
        ))

if __name__ == "__main__":
    main()
