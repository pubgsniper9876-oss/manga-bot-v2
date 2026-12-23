import os, sys, re, json, time, traceback, unicodedata
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

LANG_STYLES = {
    "Hinglish": "Write in HINGLISH: casual Indian mix of Hindi and English, in plain Latin (A-Z) letters only.",
    "Roman Hindi": "Write in ROMAN HINDI: Hindi language written ONLY in plain Latin/English letters.",
    "Roman Urdu": "Write in ROMAN URDU: Urdu language written ONLY in plain Latin/English letters.",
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
        dev.get_providers = lambda device=None: (["CPUExecutionProvider"] if str(device).lower() == "cpu"
                                                 else ["CUDAExecutionProvider", "CPUExecutionProvider"])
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
        return {"detector": "RT-DETR-v2", "ocr": self.cfg["ocr_model"],
                "inpainter": self.cfg["inpainter"], "translator": "Custom"}.get(name)

    def is_gpu_enabled(self):
        return bool(self.cfg.get("use_gpu", False))

    def get_credentials(self, service=""):
        return {}

    def get_llm_settings(self):
        return {"extra_context": "", "image_input_enabled": False, "temperature": 0.3}

    def get_hd_strategy_settings(self):
        return {"strategy": self.cfg.get("hd_strategy", "Resize"),
                "resize_limit": int(self.cfg.get("resize_limit", 2048)),
                "crop_margin": 512, "crop_trigger_size": 512}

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

def plan_chunks(img_rgb, ratio=2.0, trigger=2.6):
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
        top = fg_px.reshape(-1, 3)[dists >= np.percentile(dists, 75)]
        fg_col = np.median(top, axis=0) if top.size >= 3 else np.array([0, 0, 0])
    else:
        fg_col = np.array([0, 0, 0]) if bg_col.mean() > 127 else np.array([255, 255, 255])
    return [int(c) for c in np.clip(fg_col, 0, 255)], [int(c) for c in np.clip(bg_col, 0, 255)]

def _dilate_mask(mask: np.ndarray, kernel_size: int = 13) -> np.ndarray:
    if mask is None or mask.size == 0:
        return mask
    k = max(3, kernel_size if kernel_size % 2 == 1 else kernel_size + 1)
    m_img = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    m_dil = m_img.filter(ImageFilter.MaxFilter(k))
    return np.array(m_dil, dtype=np.uint8)

def _fast_white_fill_and_mask(img: np.ndarray, mask: np.ndarray, blks):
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

            med = np.median(bg_pixels.reshape(-1, 3), axis=0)
            std = np.std(bg_pixels.reshape(-1, 3), axis=0).mean()

            is_white_bubble = np.all(med >= 230) and std < 20.0
            is_solid_bubble = std < 22.0
            if is_white_bubble or is_solid_bubble:
                fill_color = np.clip(med, 248, 255).astype(np.uint8) if is_white_bubble else np.clip(med, 0, 255).astype(np.uint8)
                # Fill ONLY the actual text mask pixels to avoid clipping oval bubble borders
                out[y1:y2, x1:x2][m_patch > 0] = fill_color
                rem_mask[y1:y2, x1:x2][m_patch > 0] = 0
        except Exception:
            continue

    return out, rem_mask

def _feather_blend(orig: np.ndarray, inpainted: np.ndarray, mask: np.ndarray, radius: float = 2.5) -> np.ndarray:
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

def _wrap_oval(draw, text, font, max_w):
    base_lines = _wrap_rect(draw, text, font, max_w)
    if len(base_lines) <= 2:
        return base_lines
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
        return base_lines
    return lines

def _detect_style(blk, text: str):
    t_cls = blk.get("text_class", "text_bubble")
    orig_txt = (blk.get("text") or "").strip()
    if t_cls in ("text_free", "text_narration"):
        return "narration"
    if "!" in orig_txt or "!" in text or (len(orig_txt) >= 3 and orig_txt.isupper() and len(orig_txt.split()) <= 4):
        return "shouting"
    return "dialogue"

def _fit(draw, text, font_path, w, h, max_fs, min_fs, spacing, stroke, layout, oval=True):
    lo, hi, best = min_fs, max_fs, None
    wrap_fn = _wrap_oval if oval else _wrap_rect
    while lo <= hi:
        fs = (lo + hi) // 2
        f = ImageFont.truetype(font_path, fs, layout_engine=layout)
        lines = wrap_fn(draw, text, f, w)
        lh = fs * spacing
        tw = max(draw.textlength(l, font=f) for l in lines) + 2 * stroke
        th = lh * len(lines) + 2 * stroke
        widest_word = max(draw.textlength(x, font=f) for x in text.split()) if text.split() else 0
        if th <= h and tw <= w + 2 and widest_word <= w:
            best = (fs, f, lines)
            lo = fs + 1
        else:
            hi = fs - 1
    if best is None:
        f = ImageFont.truetype(font_path, min_fs, layout_engine=layout)
        best = (min_fs, f, _wrap_rect(draw, text, f, w))
    return best

def render_block_meta(img_rgb, blocks_meta, cfg):
    im = Image.fromarray(img_rgb).convert("RGB")
    draw = ImageDraw.Draw(im)
    layout = ImageFont.Layout.RAQM if (cfg.get("use_raqm") and ImageFont.core.HAVE_RAQM) else ImageFont.Layout.BASIC
    base_spacing = float(cfg.get("line_spacing", 1.15))
    target_lang = cfg.get("target_lang", "Hinglish")
    cfg_max_fs = int(cfg.get("max_font_size", 56))
    min_fs = max(18, int(cfg.get("min_font_size", 18)))

    for blk in blocks_meta:
        text = _sanitize_text(blk.get("translation") or "", target_lang)
        if len(text) < 2 and not text.isalnum():
            continue
        style = _detect_style(blk, text)
        # Smart casing: UPPERCASE for speech bubbles & shouting, Normal/Mixed case for narration/system boxes
        if cfg.get("upper_case") and style != "narration":
            text = text.upper()
        ox1, oy1, ox2, oy2 = [int(v) for v in blk["xyxy"][:4]]
        orig_cx, orig_cy = (ox1 + ox2) / 2.0, (oy1 + oy2) / 2.0
        x1, y1, x2, y2 = ox1, oy1, ox2, oy2
        b_xyxy = blk.get("bubble_xyxy")
        use_oval = (style != "narration")

        if cfg.get("use_bubble_area", True) and b_xyxy is not None and blk.get("text_class") == "text_bubble":
            bx1, by1, bx2, by2 = [int(v) for v in b_xyxy[:4]]
            bw, bh = bx2 - bx1, by2 - by1
            ix, iy = max(6, int(bw * 0.14)), max(6, int(bh * 0.14))
            cx1, cy1, cx2, cy2 = bx1 + ix, by1 + iy, bx2 - ix, by2 - iy
            if (cx2 - cx1) > 28 and (cy2 - cy1) > 28:
                x1, y1, x2, y2 = cx1, cy1, cx2, cy2

        w, h = max(14, x2 - x1), max(14, y2 - y1)
        pad_x = max(2, int(w * 0.05))
        pad_y = max(2, int(h * 0.05))
        rx1, ry1 = x1 + pad_x, y1 + pad_y
        rw, rh = max(10, w - 2 * pad_x), max(10, h - 2 * pad_y)
        anchor_cx = 0.75 * orig_cx + 0.25 * (rx1 + rw / 2.0)
        anchor_cy = 0.75 * orig_cy + 0.25 * (ry1 + rh / 2.0)

        orig_lh = blk.get("orig_line_height")
        if orig_lh and orig_lh > 8:
            target_max = int(np.clip(orig_lh * (1.28 if style == "shouting" else 1.15), max(min_fs + 4, 24), cfg_max_fs))
        else:
            target_max = min(cfg_max_fs, 48 if style == "shouting" else 38)

        spacing = 1.08 if style == "narration" else base_spacing
        base_stroke = int(cfg.get("outline_width", 1)) if cfg.get("outline", True) else 0
        stroke = max(base_stroke, 2) if style == "shouting" else base_stroke

        fs, font, lines = _fit(
            draw, text, cfg["font_path"], rw, rh,
            target_max, min_fs, spacing, stroke, layout, oval=use_oval
        )
        lh = fs * spacing
        line_heights = []
        for ln in lines:
            try:
                bb = draw.textbbox((0, 0), ln, font=font, stroke_width=stroke)
                line_heights.append(bb[3] - bb[1])
            except Exception:
                line_heights.append(fs)
        total_h = lh * (len(lines) - 1) + (line_heights[-1] if line_heights else fs)
        y = anchor_cy - total_h / 2.0

        color = cfg.get("font_color", "#000000")
        bg_col = blk.get("bg_color")
        if cfg.get("auto_color") and blk.get("font_color"):
            fc = blk["font_color"]
            if isinstance(fc, (tuple, list)) and len(fc) >= 3:
                color = tuple(int(c) for c in fc[:3])

        outline_color = cfg.get("outline_color", "#FFFFFF")
        if isinstance(color, tuple):
            fg_lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
            if fg_lum < 130:
                outline_color = "#FFFFFF"
            else:
                outline_color = "#000000"
            if bg_col and isinstance(bg_col, list) and len(bg_col) >= 3:
                bg_lum = 0.299 * bg_col[0] + 0.587 * bg_col[1] + 0.114 * bg_col[2]
                if bg_lum > 225 and fg_lum < 110 and style != "shouting":
                    stroke = 0
                elif bg_lum < 60 and fg_lum > 180 and style != "shouting":
                    # Clean bright text on dark/black system boxes without heavy border
                    stroke = min(stroke, 1)

        angle = float(blk.get("angle") or 0.0)
        if abs(angle) >= 1.5:
            # Render onto a transparent RGBA canvas, rotate to match tilted box, and composite centered
            pad = max(12, stroke * 3 + 8)
            max_lw = int(max(draw.textlength(ln, font=font) for ln in lines)) + 2 * pad
            canvas_h = int(total_h) + 2 * pad
            txt_layer = Image.new("RGBA", (max_lw, canvas_h), (0, 0, 0, 0))
            tdraw = ImageDraw.Draw(txt_layer)
            ty = float(pad)
            fill_rgba = (*color, 255) if isinstance(color, tuple) else color
            stroke_rgba = outline_color
            for ln in lines:
                lw = tdraw.textlength(ln, font=font)
                tx = (max_lw - lw) / 2.0
                tdraw.text((tx, ty), ln, font=font, fill=fill_rgba, stroke_width=stroke, stroke_fill=stroke_rgba)
                ty += lh
            rotated = txt_layer.rotate(-angle, resample=Image.BICUBIC, expand=True)
            px = int(round(anchor_cx - rotated.width / 2.0))
            py = int(round(anchor_cy - rotated.height / 2.0))
            im.paste(rotated, (px, py), rotated)
        else:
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
    """Return text rotation angle in degrees from textblock metadata if present."""
    ang = getattr(blk, "angle", None)
    if ang is not None:
        try:
            a = float(ang)
            if abs(a) > 0.5 and abs(a) < 89.5:
                return round(a, 1)
            # Some detectors report radians
            if abs(a) > 0 and abs(a) <= 1.57:
                deg = float(np.degrees(a))
                if 1.0 < abs(deg) < 89.0:
                    return round(deg, 1)
        except Exception:
            pass
    # Fallback: try polygon/lines if available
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
        bootstrap(cfg["repo_dir"], cfg.get("backend", "onnx"))
        from modules.detection.factory import DetectionEngineFactory
        from modules.ocr.processor import OCRProcessor
        from pipeline.inpainting import InpaintingHandler, call_inpaint_image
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
        print("[ct-pass1] loading RT-DETR-v2 + OCR + LaMa...", flush=True)
        self.detector = DetectionEngineFactory.create_engine(self.settings, "RT-DETR-v2", cfg.get("backend", "onnx"))
        self.ocr = OCRProcessor()
        self.ocr.initialize(self.main, cfg["source_lang"])
        self.inpainter = InpaintingHandler(self.main)
        self.call_inpaint = call_inpaint_image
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

        mask = _dilate_mask(raw_mask, kernel_size=int(self.cfg.get("mask_dilate", 13)))
        pre_clean, rem_mask = _fast_white_fill_and_mask(img, mask, blks)

        if np.any(rem_mask):
            inpainted = self.call_inpaint(self.inpainter, pre_clean, rem_mask, self.get_config(self.settings), blk_list=blks)
            inpainted = self.imk.convert_scale_abs(inpainted)
            clean = _feather_blend(pre_clean, inpainted, rem_mask, radius=2.5)
        else:
            clean = pre_clean

        self.best_area(blks, img, clean)
        return clean, _serialize_blocks(blks, sampled_colors)

    def extract_page(self, img):
        if not self.cfg.get("split_strips", True):
            clean, meta = self.extract_chunk(img)
            return [{"clean": clean, "blocks": meta}]
        chunks = plan_chunks(img, float(self.cfg.get("chunk_ratio", 2.0)))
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
            img = np.array(Image.open(p).convert("RGB"))
            chunks = [{"clean": img, "blocks": []}]

        page_dict = {}
        chunk_records = []
        b_idx = 0

        for ci, ch in enumerate(chunks):
            c_name = f"p{i:04d}_c{ci:02d}.png"
            c_path = os.path.join(clean_dir, c_name)
            Image.fromarray(ch["clean"]).save(c_path)
            b_records = []
            for blk in ch["blocks"]:
                bid = f"b{b_idx}"
                b_idx += 1
                page_dict[bid] = blk["text"]
                blk_copy = dict(blk)
                blk_copy["id"] = bid
                b_records.append(blk_copy)
            chunk_records.append({"clean_file": c_name, "blocks": b_records})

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

    print(f"[ct-pass2] Using font: {cfg.get('font_path')}", flush=True)
    if clean_dir_override and os.path.isdir(clean_dir_override):
        print(f"[ct-pass2] Using EXTERNAL CLEAN IMAGES from: {clean_dir_override}", flush=True)

    for rec in manifest["files"]:
        rel = rec["filename"]
        dst = os.path.join(out_dir, rel)
        page_map = pages_tr.get(rel, {})
        try:
            ext_img_path = os.path.join(clean_dir_override, rel) if clean_dir_override else None
            if ext_img_path and os.path.exists(ext_img_path):
                full_clean = np.array(Image.open(ext_img_path).convert("RGB"))
                all_blocks = []
                y_offset = 0
                for ch in rec["chunks"]:
                    c_path = os.path.join(clean_dir, ch["clean_file"])
                    c_h = Image.open(c_path).height if os.path.exists(c_path) else 0
                    for blk in ch["blocks"]:
                        b_copy = dict(blk)
                        bx1, by1, bx2, by2 = b_copy["xyxy"]
                        b_copy["xyxy"] = [bx1, by1 + y_offset, bx2, by2 + y_offset]
                        if b_copy.get("bubble_xyxy"):
                            ax1, ay1, ax2, ay2 = b_copy["bubble_xyxy"]
                            b_copy["bubble_xyxy"] = [ax1, ay1 + y_offset, ax2, ay2 + y_offset]
                        bid = b_copy["id"]
                        if isinstance(page_map, dict):
                            b_copy["translation"] = str(page_map.get(bid, b_copy["text"]))
                        all_blocks.append(b_copy)
                    y_offset += c_h
                final_img = render_block_meta(full_clean, all_blocks, cfg)
            else:
                outs = []
                for ch in rec["chunks"]:
                    c_img = np.array(Image.open(os.path.join(clean_dir, ch["clean_file"])).convert("RGB"))
                    blocks = ch["blocks"]
                    for blk in blocks:
                        bid = blk["id"]
                        if isinstance(page_map, dict):
                            blk["translation"] = str(page_map.get(bid, blk["text"]))
                    outs.append(render_block_meta(c_img, blocks, cfg))
                final_img = outs[0] if len(outs) == 1 else np.concatenate(outs, axis=0)

            _save(final_img, dst, cfg)
            rendered += 1
            print(f"[ct-pass2] rendered {rel}", flush=True)
        except Exception as e:
            fails.append((rel, str(e)[:300]))
            print(f"[ct-pass2] ERROR rendering {rel}: {e}", flush=True)

    if report_path:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump({"pages": len(manifest["files"]), "rendered": rendered, "failed": fails}, f, ensure_ascii=False)
    print(f"[ct-pass2] DONE! Rendered {rendered}/{len(manifest['files'])} pages.", flush=True)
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
