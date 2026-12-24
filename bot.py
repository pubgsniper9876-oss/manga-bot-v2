import os

for _thread_env_var in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS",
):
    os.environ.setdefault(_thread_env_var, os.environ.get("BOT_CPU_THREADS", "4"))

import io
import re
import sys
import json
import time
import uuid
import shutil
import zipfile
import threading
import subprocess
import unicodedata
from pathlib import Path

import requests
from PIL import Image as _PILImage
_PILImage.MAX_IMAGE_PIXELS = None

# Optional Auto Kaggle GPU runner
try:
    from kaggle_gpu_runner import run_kaggle_gpu_clean
    _HAS_KAGGLE_RUNNER = True
except Exception:
    run_kaggle_gpu_clean = None
    _HAS_KAGGLE_RUNNER = False

# ================= Configuration & Secrets =================
BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
AUTH_USERS_STR = os.environ.get("AUTHORIZED_USERS", "")

if not BOT_TOKEN:
    print("❌ Error: BOT_TOKEN missing from repository secrets!", flush=True)
    sys.exit(1)

AUTHORIZED_USERS = [int(u.strip()) for u in AUTH_USERS_STR.split(",") if u.strip().isdigit()]
API = f"https://api.telegram.org/bot{BOT_TOKEN}"
FILE_API = f"https://api.telegram.org/file/bot{BOT_TOKEN}"
TG_MAX_DL_BYTES = int(19.5 * 1024 * 1024)  # Telegram Bot API standard download cap (~20 MB)

print(f"[BOOT] Starting Bot API Polling (v3 Pro + Auto Kaggle GPU)... AUTHORIZED_USERS={AUTHORIZED_USERS} | KAGGLE_RUNNER={_HAS_KAGGLE_RUNNER}", flush=True)

# ================= Telegram Bot API Helpers =================
def tg_call(method, data=None, files=None, timeout=30):
    try:
        if files:
            r = requests.post(f"{API}/{method}", data=data, files=files, timeout=timeout)
        else:
            r = requests.post(f"{API}/{method}", json=data, timeout=timeout)
        return r.json()
    except Exception as e:
        print(f"[TG ERR] {method}: {e}", flush=True)
        return {"ok": False, "description": str(e)}

def send_msg(chat_id, text, reply_markup=None):
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "Markdown"}
    if reply_markup:
        payload["reply_markup"] = reply_markup
    res = tg_call("sendMessage", payload)
    if not res.get("ok"):
        payload.pop("parse_mode", None)
        res = tg_call("sendMessage", payload)
    return res.get("result", {})

def edit_msg(chat_id, message_id, text, reply_markup=None):
    payload = {"chat_id": chat_id, "message_id": message_id, "text": text, "parse_mode": "Markdown"}
    if reply_markup:
        payload["reply_markup"] = reply_markup
    res = tg_call("editMessageText", payload)
    if not res.get("ok"):
        payload.pop("parse_mode", None)
        tg_call("editMessageText", payload)

def answer_cb(cb_id, text=None):
    payload = {"callback_query_id": cb_id}
    if text:
        payload["text"] = text
    tg_call("answerCallbackQuery", payload)

def send_doc(chat_id, file_path, caption=""):
    fsize_mb = os.path.getsize(file_path) / (1024 * 1024)
    print(f"[SEND_DOC] Uploading {os.path.basename(file_path)} ({fsize_mb:.2f} MB)...", flush=True)
    with open(file_path, "rb") as f:
        res = tg_call(
            "sendDocument",
            data={"chat_id": chat_id, "caption": caption, "parse_mode": "Markdown"},
            files={"document": (os.path.basename(file_path), f)},
            timeout=300,
        )
    if not res.get("ok"):
        print(f"[SEND_DOC RETRY PLAIN] {res}", flush=True)
        with open(file_path, "rb") as f:
            res = tg_call(
                "sendDocument",
                data={"chat_id": chat_id, "caption": caption.replace("*", "").replace("`", "")},
                files={"document": (os.path.basename(file_path), f)},
                timeout=300,
            )
    if not res.get("ok"):
        print(f"[SEND_DOC FAIL] {res}", flush=True)
    return res

def download_tg_file(file_id, dest_path):
    info = tg_call("getFile", {"file_id": file_id})
    if not info.get("ok"):
        raise RuntimeError(f"getFile failed: {info}")
    rel_path = info["result"]["file_path"]
    url = f"{FILE_API}/{rel_path}"
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
    return dest_path

# ================= Paths =================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "bot_data"
FONTS_DIR = DATA_DIR / "fonts"
PROMPTS_DIR = DATA_DIR / "prompts"
USERS_FILE = DATA_DIR / "user_settings.json"
BASE_STAGING = BASE_DIR / "workspace"

for d in [DATA_DIR, FONTS_DIR, PROMPTS_DIR, BASE_STAGING]:
    d.mkdir(parents=True, exist_ok=True)

# ================= Defaults =================
CFG_VERSION = 3
CHAPTER_COUNTS = [1, 2, 3, 5, 10, 20, 30, 50]

TARGET_LANGS = [
    ("Hinglish", "Hinglish"),
    ("Roman Hindi", "Roman Hindi"),
    ("Roman Urdu", "Roman Urdu"),
    ("English", "English"),
    ("Hindi (Devanagari)", "Hindi (Devanagari)"),
]

OUTPUT_FORMATS = [
    ("ZIP Package", "zip"), ("CBZ Archive", "cbz"), ("PDF Document", "pdf"),
]

DEFAULT_HINGLISH_PROMPT = (
    "Translate into natural, punchy Hinglish like an anime Hindi dub (short, crisp dialogues that fit speech bubbles cleanly). "
    "Use plain English (A-Z) letters only — NO Devanagari, NO emojis, NO fancy symbols. "
    "Keep character names, item names, skills, and game stats in clean English."
)

def _load_settings():
    if USERS_FILE.exists():
        try:
            return json.loads(USERS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}

def _save_settings(data):
    USERS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")

def _load_user_prompts():
    pfile = PROMPTS_DIR / "user_prompts.json"
    if pfile.exists():
        try:
            return json.loads(pfile.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"Standard Workflow": DEFAULT_HINGLISH_PROMPT}

user_settings = _load_settings()
pending_files = {}     # uid -> {"mode", "expected_count", "files": [], "collecting": bool}
batch_jobs = {}        # uid -> list of job dicts from Pass 1
clean_collector = {}   # uid -> {"expected_count", "files": [], "collecting": bool}
awaiting_master = {}   # uid -> True when waiting for single master JSON
pending_pass2 = {}     # uid -> {"jobs_and_jsons": [(job, json_path), ...]}
font_upload_slot = {}  # uid -> "dialogue" | "shout" | "system"

def get_cfg(uid):
    k = str(uid)
    changed = False
    if k not in user_settings:
        user_settings[k] = {
            "cfg_version": CFG_VERSION,
            "source_lang": "auto",
            "target_lang": "Hinglish",
            "output_format": "zip",
            "font_name": None,
            "shout_font_name": None,
            "system_font_name": None,
            "inpainter": "LaMa",
            "max_font_size": 52,
            "min_font_size": 18,
            "upper_case": True,
            "outline_width": 1,
            "resize_limit": 1600,
            "clean_mode": "cpu",
        }
        changed = True
    else:
        c = user_settings[k]
        if int(c.get("cfg_version", 1)) < CFG_VERSION:
            c["max_font_size"] = 52
            c["min_font_size"] = 18
            c["outline_width"] = 1
            if int(c.get("resize_limit", 2048)) == 2048:
                c["resize_limit"] = 1600
            c.setdefault("shout_font_name", None)
            c.setdefault("system_font_name", None)
            c["cfg_version"] = CFG_VERSION
            changed = True
        for dk, dv in (
            ("shout_font_name", None),
            ("system_font_name", None),
            ("clean_mode", "cpu"),
            ("resize_limit", 1600),
            ("outline_width", 1),
        ):
            if dk not in c:
                c[dk] = dv
                changed = True
    if changed:
        _save_settings(user_settings)
    return user_settings[k]

def list_fonts():
    return sorted([f.name for f in FONTS_DIR.glob("*") if f.suffix.lower() in (".ttf", ".otf")])

def is_authorized(uid):
    if not AUTHORIZED_USERS:
        return True
    return uid in AUTHORIZED_USERS

def _norm_key(name):
    base = os.path.splitext(os.path.basename(name))[0].lower()
    for suf in ("_cleaned", "_clean", "_translate", "_hinglish", "-cleaned", "-clean"):
        if base.endswith(suf):
            base = base[: -len(suf)]
    return re.sub(r"[^a-z0-9]+", "", base)


# ================= Live JOB STATUS Dashboard =================
def _fmt_mmss(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    return f"{s // 60:02d}:{s % 60:02d}"

def _progress_bar(done: int, total: int, width: int = 10) -> str:
    if total <= 0:
        return "░" * width
    filled = int(round((done / total) * width))
    filled = max(0, min(width, filled))
    return "▰" * filled + "▱" * (width - filled)

def _build_job_status(job_id: str, stage: str, ch_done: int, ch_total: int,
                      pg_done: int, pg_total: int, start_ts: float,
                      chapter_lines=None, errors=None) -> str:
    elapsed = time.time() - start_ts
    pct = int(round((pg_done / pg_total) * 100)) if pg_total > 0 else (int(round((ch_done / ch_total) * 100)) if ch_total > 0 else 0)
    pct = max(0, min(100, pct))
    left = max(0, pg_total - pg_done)
    eta = ((elapsed / pg_done) * left) if (pg_done > 0 and left > 0) else 0.0
    bar = _progress_bar(pg_done if pg_total > 0 else ch_done, pg_total if pg_total > 0 else ch_total)
    lines = [
        "📊 **JOB STATUS**",
        "━━━━━━━━━━━━━━━━",
        f"🆔 `{job_id}`",
        f"⚙️ Stage: {stage}",
        f"📚 Chapters: `{ch_done}/{ch_total}`",
        "",
        f"`{bar}` **{pct}%**",
        f"📄 Pages: `{pg_done} / {pg_total}`  ⏳ Left: `{left}`",
        f"🕐 Elapsed: `{_fmt_mmss(elapsed)}`  ⏱ ETA: `{_fmt_mmss(eta)}`",
    ]
    if chapter_lines:
        lines.append("")
        lines.append("📖 **Chapter details**")
        lines.extend(chapter_lines[-8:])
    err_txt = "none" if not errors else f"{len(errors)} failed"
    lines.append(f"{'✅' if not errors else '⚠️'} Errors: `{err_txt}`")
    return "\n".join(lines)

def _safe_cleanup(path):
    try:
        if not path:
            return
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        elif os.path.isfile(path):
            os.remove(path)
    except Exception as e:
        print(f"[CLEANUP WARN] {e}", flush=True)

# ================= Text Sanitizer =================
_CHAR_MAP = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ",
    "\u200b": "", "\ufeff": "", "\u2022": "-",
}

def _clean_latin_text(s):
    if not isinstance(s, str):
        return s
    for k, v in _CHAR_MAP.items():
        s = s.replace(k, v)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if 32 <= ord(ch) < 127 or ch in "\n\r\t")
    return re.sub(r"[ \t]+", " ", s).strip()

def sanitize_json_for_font(json_path, target_lang):
    if target_lang in ("Hindi (Devanagari)", "Urdu (script)"):
        return
    try:
        p = Path(json_path)
        data = json.loads(p.read_text(encoding="utf-8"))

        def _walk(obj):
            if isinstance(obj, dict):
                out = {}
                for k, v in obj.items():
                    if k in ("translation", "translated", "text_translated") and isinstance(v, str):
                        out[k] = _clean_latin_text(v)
                    else:
                        out[k] = _walk(v)
                return out
            elif isinstance(obj, list):
                return [_walk(x) for x in obj]
            return obj

        cleaned = _walk(data)
        p.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"[SANITIZE WARN] {e}", flush=True)

# ================= Engine Runtime Bootstrap =================
CT_RUNTIME_DIR = BASE_DIR / "ct_runtime"
CT_VENV_DIR = CT_RUNTIME_DIR / "venv"
CT_REPO_DIR = CT_RUNTIME_DIR / "comic-translate"
CT_FONT_DIR = CT_RUNTIME_DIR / "fonts"
CT_CLI = BASE_DIR / "ct_cli.py"
CT_REPO_REF = os.environ.get("CT_REPO_REF", "8977b91a4f7a40c3917c5a268e9e7d78e1d818da")
CT_REPO_URL = f"https://github.com/ogkalu2/comic-translate/archive/{CT_REPO_REF}.zip"
CT_PIP_PACKAGES = [
    "numpy", "pillow", "requests", "setuptools", "certifi", "onnxruntime", "pyside6-essentials",
    "mahotas", "msgpack", "py7zr", "rarfile", "pypdfium2", "keyring", "jaconv", "wget", "shapely",
    "pyclipper", "six", "send2trash", "PyJWT", "natsort", "psutil", "packaging", "tokenizers",
]
CT_FONTS = {
    "ComicNeue-Bold.ttf": "comicneue/ComicNeue-Bold.ttf",
    "NotoSansDevanagari.ttf": "notosansdevanagari/NotoSansDevanagari%5Bwdth,wght%5D.ttf",
}
_SYS_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_ct_setup_lock = threading.Lock()

def _ct_python():
    return CT_VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

def ensure_engine():
    import urllib.request, glob
    with _ct_setup_lock:
        try:
            CT_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
            marker = CT_RUNTIME_DIR / ".deps_ok"
            wanted = ",".join(CT_PIP_PACKAGES)
            if not (marker.exists() and marker.read_text() == wanted and _ct_python().exists()):
                subprocess.run([sys.executable, "-m", "venv", str(CT_VENV_DIR)], check=True)
                subprocess.run([str(_ct_python()), "-m", "pip", "install", "-q", "--disable-pip-version-check"] + CT_PIP_PACKAGES, check=True)
                marker.write_text(wanted)

            ref_file = CT_RUNTIME_DIR / ".repo_ref"
            if not ((CT_REPO_DIR / "modules").is_dir() and ref_file.exists() and ref_file.read_text() == CT_REPO_REF):
                zpath = CT_RUNTIME_DIR / "repo.zip"
                tmp = CT_RUNTIME_DIR / "_repo_tmp"
                urllib.request.urlretrieve(CT_REPO_URL, str(zpath))
                shutil.rmtree(tmp, ignore_errors=True)
                with zipfile.ZipFile(zpath) as z:
                    z.extractall(tmp)
                hits = glob.glob(str(tmp / "**" / "comic.py"), recursive=True)
                if not hits:
                    return "comic.py not found in downloaded zip"
                shutil.rmtree(CT_REPO_DIR, ignore_errors=True)
                shutil.move(os.path.dirname(hits[0]), str(CT_REPO_DIR))
                ref_file.write_text(CT_REPO_REF)
                shutil.rmtree(tmp, ignore_errors=True)
                if zpath.exists():
                    zpath.unlink()

            CT_FONT_DIR.mkdir(parents=True, exist_ok=True)
            for fn, rel in CT_FONTS.items():
                dst = CT_FONT_DIR / fn
                if not dst.exists():
                    try:
                        urllib.request.urlretrieve("https://github.com/google/fonts/raw/main/ofl/" + rel, str(dst))
                    except Exception:
                        pass
            return None
        except Exception as e:
            return str(e)

def _pick_font(cfg):
    if cfg.get("font_name"):
        f = FONTS_DIR / cfg["font_name"]
        if f.exists():
            return str(f)
    for f in list_fonts():
        return str(FONTS_DIR / f)
    if cfg.get("target_lang") == "Hindi (Devanagari)":
        dev = CT_FONT_DIR / "NotoSansDevanagari.ttf"
        if dev.exists():
            return str(dev)
    return str(CT_FONT_DIR / "ComicNeue-Bold.ttf")

def _pick_shout_font(cfg, base_fp):
    name = cfg.get("shout_font_name")
    if name:
        f = FONTS_DIR / name
        if f.exists():
            return str(f)
    return base_fp

def _pick_system_font(cfg, base_fp):
    name = cfg.get("system_font_name")
    if name:
        f = FONTS_DIR / name
        if f.exists():
            return str(f)
    if cfg.get("target_lang") not in ("Hindi (Devanagari)", "Urdu (script)"):
        for cand in _SYS_FONT_CANDIDATES:
            if os.path.exists(cand):
                return cand
    return base_fp

def _write_ct_config(cfg, path, is_clean_render=False):
    prompts = _load_user_prompts()
    extra_rule = prompts.get("Standard Workflow", DEFAULT_HINGLISH_PROMPT)
    main_fp = _pick_font(cfg)
    ct_cfg = {
        "backend": "onnx",
        "use_gpu": False,
        "skip_inpaint": bool(is_clean_render),
        "source_lang": {"auto": "Auto", "ja": "Japanese", "ko": "Korean", "en": "English", "zh": "Chinese"}.get(cfg["source_lang"], "Auto"),
        "target_lang": cfg["target_lang"],
        "extra_rules": extra_rule,
        "ocr_model": "Default",
        "inpainter": cfg.get("inpainter", "LaMa"),
        "hd_strategy": "Resize",
        "resize_limit": int(cfg.get("resize_limit", 1600)),
        "mask_dilate": 0 if is_clean_render else 13,
        "font_path": main_fp,
        "shout_font_path": _pick_shout_font(cfg, main_fp),
        "system_font_path": _pick_system_font(cfg, main_fp),
        "max_font_size": int(cfg.get("max_font_size", 52)),
        "min_font_size": int(cfg.get("min_font_size", 18)),
        "line_spacing": 1.12,
        "upper_case": bool(cfg.get("upper_case", True)),
        "font_color": "#000000",
        "auto_color": True,
        "outline": True,
        "outline_color": "#FFFFFF",
        "outline_width": int(cfg.get("outline_width", 1)),
        "use_bubble_area": True,
        "use_raqm": cfg["target_lang"] in ("Hindi (Devanagari)", "Urdu (script)"),
        "split_strips": True,
        "chunk_ratio": 2.5,
        "jpg_quality": 95,
    }
    Path(path).write_text(json.dumps(ct_cfg, ensure_ascii=False), encoding="utf-8")

# ================= Extraction & Output Packing =================
IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp")

def _nat_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]

def extract_pdf(path, dest_dir):
    import fitz
    doc = fitz.open(path)
    mat = fitz.Matrix(200 / 72, 200 / 72)
    for i, page in enumerate(doc, 1):
        pix = page.get_pixmap(matrix=mat, alpha=False)
        pix.save(os.path.join(dest_dir, f"page_{i:03d}.jpg"))
    doc.close()

def extract_zip(path, dest_dir):
    with zipfile.ZipFile(path, "r") as zf:
        zf.extractall(dest_dir)
    used_names = set()
    for root, _, files in os.walk(dest_dir, topdown=False):
        for f in sorted(files, key=_nat_key):
            if f.lower().endswith(IMG_EXTS):
                src = os.path.join(root, f)
                if root == dest_dir:
                    used_names.add(f.lower())
                    continue
                target_name = f
                if target_name.lower() in used_names:
                    parent = re.sub(r"[^a-zA-Z0-9_-]+", "_", os.path.basename(root))
                    target_name = f"{parent}_{f}"
                dst = os.path.join(dest_dir, target_name)
                idx_dup = 1
                while os.path.exists(dst) and dst != src:
                    stem, ext = os.path.splitext(target_name)
                    dst = os.path.join(dest_dir, f"{stem}_{idx_dup}{ext}")
                    idx_dup += 1
                shutil.move(src, dst)
                used_names.add(os.path.basename(dst).lower())
        if root != dest_dir:
            try:
                os.rmdir(root)
            except Exception:
                pass

def _resize_for_compress(im, max_w):
    if max_w and im.width > max_w:
        ratio = max_w / im.width
        return im.resize((max_w, max(1, int(im.height * ratio))), _PILImage.LANCZOS)
    return im

def _encode_jpeg_bytes(img_path: Path, q: int, max_w):
    with _PILImage.open(img_path) as raw_im:
        rgb = raw_im.convert("RGB")
        if max_w and rgb.width > max_w:
            rgb = _resize_for_compress(rgb, max_w)
        w, h = rgb.size
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=q, optimize=True, progressive=True)
        return buf.getvalue(), w, h

def _pack_chapter_under_limit(images, fmt: str, final_file: str, max_bytes: int):
    compression_steps = [
        (94, None),
        (90, 1800),
        (86, 1600),
        (82, 1440),
        (76, 1280),
        (70, 1200),
        (62, 1080),
        (54, 960),
        (46, 860),
        (38, 780),
    ]

    try:
        import fitz as _fitz
        has_fitz = True
    except Exception:
        _fitz = None
        has_fitz = False

    for q, max_w in compression_steps:
        if fmt == "pdf":
            if has_fitz:
                pdf = _fitz.open()
                for p in images:
                    jbytes, w, h = _encode_jpeg_bytes(p, q, max_w)
                    page = pdf.new_page(width=float(w), height=float(h))
                    page.insert_image(page.rect, stream=jbytes)
                pdf.save(final_file, garbage=3, deflate=True)
                pdf.close()
            else:
                pil_imgs = []
                for p in images:
                    with _PILImage.open(p) as raw_im:
                        pil_imgs.append(_resize_for_compress(raw_im.convert("RGB"), max_w))
                pil_imgs[0].save(
                    final_file, "PDF", resolution=100.0,
                    save_all=True, append_images=pil_imgs[1:],
                    quality=q, optimize=True, progressive=True,
                )
                for im_obj in pil_imgs:
                    im_obj.close()
        else:
            with zipfile.ZipFile(final_file, "w", zipfile.ZIP_STORED) as zf:
                for p in images:
                    jbytes, _, _ = _encode_jpeg_bytes(p, q, max_w)
                    arc_name = f"{p.stem}.jpg"
                    zf.writestr(arc_name, jbytes)

        if os.path.getsize(final_file) <= max_bytes:
            return q, max_w

    return compression_steps[-1]

def run_pass1_batch(chat_id, uid, status_msg_id, mode, items):
    try:
        cfg = get_cfg(uid)
        err = ensure_engine()
        if err:
            edit_msg(chat_id, status_msg_id, f"❌ **Engine setup fail:**\n`{err[:600]}`")
            return

        jobs = []
        total = len(items)
        job_id = uuid.uuid4().hex[:8]
        start_ts = time.time()
        ch_details = []
        p1_errors = []
        total_pages_est = 0
        pages_done_global = 0
        auto_cleaned_count = 0
        master_payload = {
            "_instructions": (
                f"Translate every dialogue text inside 'chapters' into natural {cfg.get('target_lang', 'Hinglish')} "
                f"like an anime Hindi dub. {DEFAULT_HINGLISH_PROMPT} "
                f"Do NOT change chapter names, page filenames, or block IDs (b0, b1...)."
            ),
            "_meta": {"total_chapters": total, "chapters": []},
            "chapters": {},
        }

        can_auto_kaggle = bool(
            _HAS_KAGGLE_RUNNER
            and os.environ.get("KAGGLE_USERNAME", "").strip()
            and os.environ.get("KAGGLE_KEY", "").strip()
            and (BASE_DIR / "manga_gpu_cleaner_kaggle_fixed.ipynb").exists()
        )

        for idx, item in enumerate(items, 1):
            base_name = os.path.splitext(item["name"])[0] or f"chapter_{idx:02d}"
            base_name = re.sub(r'[\\/:*?"<>|]', "_", base_name).strip()
            job_dir = BASE_STAGING / str(uid) / f"ch_{idx:02d}_{base_name}"
            if job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)
            in_dir = job_dir / "input"
            work_dir = job_dir / "work"
            in_dir.mkdir(parents=True, exist_ok=True)
            work_dir.mkdir(parents=True, exist_ok=True)

            edit_msg(chat_id, status_msg_id, _build_job_status(
                job_id, f"Downloading `{base_name}`...", idx - 1, total,
                pages_done_global, max(pages_done_global, total_pages_est), start_ts, ch_details, p1_errors
            ))
            fname = item["name"].lower()
            ext = os.path.splitext(fname)[1] or ".jpg"
            dl_path = str(job_dir / f"src{ext}")
            is_gpu_mode = (cfg.get("clean_mode", "cpu") == "gpu")
            keep_archive_for_kaggle = bool(is_gpu_mode and can_auto_kaggle)

            try:
                download_tg_file(item["file_id"], dl_path)
                if fname.endswith(".pdf") or mode == "pdf":
                    extract_pdf(dl_path, str(in_dir))
                elif fname.endswith((".zip", ".cbz")) or mode == "archive":
                    extract_zip(dl_path, str(in_dir))
                else:
                    shutil.move(dl_path, str(in_dir / f"page_{idx:03d}{ext}"))
            except Exception as dl_err:
                p1_errors.append(base_name)
                ch_details.append(f"❌ {idx}. {base_name}: download/extract failed")
                send_msg(chat_id, f"❌ **`{base_name}` download/extract fail:** `{str(dl_err)[:220]}`")
                _safe_cleanup(dl_path)
                _safe_cleanup(str(job_dir))
                continue

            if not keep_archive_for_kaggle:
                _safe_cleanup(dl_path)

            cfg_path = str(job_dir / "ct_cfg.json")
            json_out = str(job_dir / f"{base_name}_translate.json")
            _write_ct_config(cfg, cfg_path, is_clean_render=is_gpu_mode)

            ch_imgs = [f for f in os.listdir(in_dir) if f.lower().endswith(IMG_EXTS)]
            ch_page_count = len(ch_imgs)
            total_pages_est += ch_page_count
            step_lbl = "Fast OCR (GPU — LaMa skipped)" if is_gpu_mode else "OCR + CPU Cleaning"
            edit_msg(chat_id, status_msg_id, _build_job_status(
                job_id, f"{step_lbl} — `{base_name}`", idx - 1, total,
                pages_done_global, total_pages_est, start_ts, ch_details, p1_errors
            ))
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["QT_QPA_PLATFORM"] = "offscreen"
            env.pop("PYTHONPATH", None)

            cmd = [
                str(_ct_python()), "-W", "ignore", str(CT_CLI),
                "--mode", "extract",
                "--repo", str(CT_REPO_DIR),
                "--input", str(in_dir),
                "--output", str(work_dir),
                "--config", cfg_path,
                "--json-out", json_out,
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, bufsize=1)
            last_ui_update = time.time()
            ch_done_pg = 0
            for line in proc.stdout:
                ln = line.rstrip()
                print(ln, flush=True)
                m = re.search(r"\[ct-pass1\]\s+(\d+)/(\d+)\s+", ln)
                if m:
                    ch_done_pg = int(m.group(1))
                    if time.time() - last_ui_update >= 3.5 or ch_done_pg == ch_page_count:
                        last_ui_update = time.time()
                        edit_msg(chat_id, status_msg_id, _build_job_status(
                            job_id, f"{step_lbl} — `{base_name}`", idx - 1, total,
                            pages_done_global + ch_done_pg, total_pages_est, start_ts, ch_details, p1_errors
                        ))
            proc.wait()
            pages_done_global += ch_page_count

            # Wipe raw input images to free runner SSD space
            _safe_cleanup(str(in_dir))

            if proc.returncode != 0 or not os.path.exists(json_out):
                p1_errors.append(base_name)
                ch_details.append(f"❌ {idx}. {base_name}: failed")
                send_msg(chat_id, f"❌ **Pass 1 fail:** `{base_name}` skip kiya gaya.")
                _safe_cleanup(dl_path)
                _safe_cleanup(str(job_dir))
                continue

            # Auto Kaggle GPU Cleaning (no website needed!)
            auto_clean_dir = None
            if keep_archive_for_kaggle and os.path.exists(dl_path):
                try:
                    edit_msg(chat_id, status_msg_id, _build_job_status(
                        job_id, f"⚡ Auto Kaggle GPU Cleaning — `{base_name}`", idx - 1, total,
                        pages_done_global, total_pages_est, start_ts, ch_details, p1_errors
                    ))
                    cleaned_zip = run_kaggle_gpu_clean(
                        input_file=dl_path,
                        notebook_path=str(BASE_DIR / "manga_gpu_cleaner_kaggle_fixed.ipynb"),
                        work_dir=str(job_dir / "kaggle_tmp"),
                    )
                    c_dir = str(job_dir / "colab_clean_pages")
                    os.makedirs(c_dir, exist_ok=True)
                    extract_zip(cleaned_zip, c_dir)
                    auto_clean_dir = c_dir
                    auto_cleaned_count += 1
                    _safe_cleanup(str(job_dir / "kaggle_tmp"))
                except Exception as kg_err:
                    print(f"[KAGGLE GPU WARN] {kg_err}", flush=True)
                    send_msg(
                        chat_id,
                        f"⚠️ **`{base_name}` Auto-Kaggle GPU fail:** `{str(kg_err)[:180]}`\n"
                        f"Aap `/useclean` se manually clean ZIP bhej sakte hain."
                    )
                finally:
                    _safe_cleanup(dl_path)

            ch_details.append(f"✅ {idx}. {base_name}: {ch_page_count}/{ch_page_count}" + (" (GPU)" if auto_clean_dir else ""))

            ch_data = json.loads(Path(json_out).read_text(encoding="utf-8"))
            master_payload["chapters"][base_name] = {"pages": ch_data.get("pages", {})}
            master_payload["_meta"]["chapters"].append(base_name)

            jobs.append({
                "job_dir": str(job_dir),
                "work_dir": str(work_dir),
                "base_name": base_name,
                "norm_key": _norm_key(base_name),
                "page_count": ch_page_count,
                "output_format": cfg.get("output_format", "zip"),
                "clean_dir": auto_clean_dir,
            })

        if not jobs:
            edit_msg(chat_id, status_msg_id, _build_job_status(
                job_id, "❌ Pass 1 failed (no chapters succeeded)", 0, total,
                pages_done_global, max(1, total_pages_est), start_ts, ch_details, p1_errors
            ))
            return

        master_json_path = str(BASE_STAGING / str(uid) / "ALL_CHAPTERS_translate.json")
        Path(master_json_path).write_text(json.dumps(master_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        batch_jobs[uid] = jobs
        awaiting_master[uid] = True
        if auto_cleaned_count == len(jobs) and len(jobs) > 0:
            clean_note = "• ⚡ **Auto Kaggle GPU Cleaning complete!** `/useclean` ki zaroorat nahi hai."
        else:
            clean_note = "• Agar **Colab/Kaggle Clean ZIPs** use karni hain, to `/useclean` dabayein."

        edit_msg(
            chat_id, status_msg_id,
            f"✅ **Pass 1 Complete!** `{len(jobs)}/{total}` chapters ek hi **`ALL_CHAPTERS_translate.json`** mein pack kar diye gaye hain.\n"
            f"🆔 Job ID: `{job_id}`\n\n"
            f"{clean_note}\n"
            f"• Translate hone ke baad wahi **1 master `.json` file** wapas bhej dein — har chapter exact apne naam se match hoga."
        )
        send_doc(chat_id, master_json_path, caption=f"📄 `ALL_CHAPTERS_translate.json` ({len(jobs)} chapters ek hi file mein)")
    except Exception as e:
        print(f"[PASS1 BATCH ERR] {e}", flush=True)
        edit_msg(chat_id, status_msg_id, f"❌ **Pass 1 error:** `{str(e)[:500]}`")

def _count_job_pages(job) -> int:
    if job.get("page_count"):
        return int(job["page_count"])
    mp = os.path.join(job["work_dir"], "manifest.json")
    try:
        with open(mp, "r", encoding="utf-8") as f:
            return len(json.load(f).get("files", []))
    except Exception:
        return 0

def run_pass2_batch(chat_id, uid, status_msg_id, jobs_and_jsons):
    try:
        cfg = get_cfg(uid)
        total = len(jobs_and_jsons)
        done = 0
        job_id = uuid.uuid4().hex[:8]
        start_ts = time.time()
        ch_details = []
        p2_errors = []
        pg_done_global = 0
        pg_total_est = sum(_count_job_pages(j) for j, _ in jobs_and_jsons)

        for idx, (job, json_path) in enumerate(jobs_and_jsons, 1):
            base = job["base_name"]
            ch_pg_est = _count_job_pages(job)
            edit_msg(chat_id, status_msg_id, _build_job_status(
                job_id, f"Rendering `{base}`...", idx - 1, total,
                pg_done_global, max(pg_done_global, pg_total_est), start_ts, ch_details, p2_errors
            ))
            sanitize_json_for_font(json_path, cfg.get("target_lang", "Hinglish"))

            job_dir = Path(job["job_dir"])
            out_dir = job_dir / "rendered"
            cfg_path = str(job_dir / "ct_cfg.json")
            has_clean = bool(job.get("clean_dir") and os.path.isdir(job["clean_dir"]))
            _write_ct_config(cfg, cfg_path, is_clean_render=has_clean)

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["QT_QPA_PLATFORM"] = "offscreen"
            env.pop("PYTHONPATH", None)

            cmd = [
                str(_ct_python()), "-W", "ignore", str(CT_CLI),
                "--mode", "render",
                "--repo", str(CT_REPO_DIR),
                "--input", str(job["work_dir"]),
                "--output", str(out_dir),
                "--config", cfg_path,
                "--json-in", json_path,
            ]
            if has_clean:
                cmd.extend(["--clean-dir", job["clean_dir"]])
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, bufsize=1)
            last_ui_update = time.time()
            ch_done_pg = 0
            for line in proc.stdout:
                ln = line.rstrip()
                print(ln, flush=True)
                m = re.search(r"\[ct-pass2\]\s+(\d+)/(\d+)\s+rendered\s+", ln)
                if m:
                    ch_done_pg = int(m.group(1))
                    if time.time() - last_ui_update >= 3.0 or ch_done_pg == int(m.group(2)):
                        last_ui_update = time.time()
                        edit_msg(chat_id, status_msg_id, _build_job_status(
                            job_id, f"Rendering `{base}`...", idx - 1, total,
                            pg_done_global + ch_done_pg, max(pg_done_global + ch_done_pg, pg_total_est),
                            start_ts, ch_details, p2_errors
                        ))
            proc.wait()

            if proc.returncode != 0:
                p2_errors.append(base)
                ch_details.append(f"❌ {idx}. {base}: render failed")
                pg_done_global += ch_pg_est
                send_msg(chat_id, f"❌ **Render fail:** `{base}`")
                _safe_cleanup(str(job_dir))
                continue

            fmt = job.get("output_format", "zip")
            images = sorted([p for p in out_dir.glob("*.*") if p.suffix.lower() in IMG_EXTS], key=lambda p: _nat_key(p.name))
            if not images:
                p2_errors.append(base)
                ch_details.append(f"❌ {idx}. {base}: no images")
                pg_done_global += ch_pg_est
                send_msg(chat_id, f"❌ `{base}` mein koi image render nahi hui.")
                _safe_cleanup(str(job_dir))
                continue

            MAX_BYTES = int(14.5 * 1024 * 1024)
            ext = "pdf" if fmt == "pdf" else ("cbz" if fmt == "cbz" else "zip")
            final_file = str(job_dir / f"{base}_Hinglish.{ext}")
            used_q, used_w = _pack_chapter_under_limit(images, fmt, final_file, MAX_BYTES)

            pg_done_global += len(images)
            pg_total_est = max(pg_total_est, pg_done_global)
            fsize_mb = os.path.getsize(final_file) / (1024 * 1024)
            fmt_label = fmt.upper()
            res_note = f", full-res q{used_q}" if used_w is None else f", {used_w}px q{used_q}"
            extra_pdf = f" ({len(images)} PDF pages, no cuts)" if fmt == "pdf" else f" ({len(images)} pages{res_note})"
            caption = (
                f"✅ **Translation complete**\n"
                f"━━━━━━━━━━━━━━━━\n"
                f"🆔 `{job_id}`\n"
                f"🖼 Pages: `{len(images)} / {len(images)}`\n"
                f"📦 Output: **{fmt_label}**{extra_pdf} • `{fsize_mb:.1f} MB`"
            )
            send_res = send_doc(chat_id, final_file, caption=caption)
            if send_res.get("ok"):
                done += 1
                ch_details.append(f"✅ {idx}. {base}: {len(images)}/{len(images)}")
            else:
                p2_errors.append(base)
                ch_details.append(f"⚠️ {idx}. {base}: upload failed")
                desc = send_res.get("description", "Unknown Telegram upload error")
                send_msg(
                    chat_id,
                    f"⚠️ **{base}** render ho gaya ({len(images)} pages, `{fsize_mb:.1f} MB`), "
                    f"par Telegram upload fail ho gaya:\n`{desc}`"
                )
            _safe_cleanup(str(job_dir))

        edit_msg(chat_id, status_msg_id, _build_job_status(
            job_id, "✅ Rendering complete", done, total,
            pg_done_global, max(pg_done_global, pg_total_est), start_ts, ch_details, p2_errors
        ))
        batch_jobs.pop(uid, None)
        awaiting_master.pop(uid, None)
        clean_collector.pop(uid, None)
        _safe_cleanup(str(BASE_STAGING / str(uid) / "ALL_CHAPTERS_translate.json"))
        _safe_cleanup(str(BASE_STAGING / str(uid) / "master_translated.json"))
    except Exception as e:
        print(f"[PASS2 BATCH ERR] {e}", flush=True)
        edit_msg(chat_id, status_msg_id, f"❌ **Pass 2 error:** `{str(e)[:500]}`")

def _ask_font_once(chat_id, uid, jobs_and_jsons):
    fonts = list_fonts()
    pending_pass2[uid] = {"jobs_and_jsons": jobs_and_jsons}
    kb_rows = [[{"text": f"🔡 {f}", "callback_data": f"p2font_{i}"}] for i, f in enumerate(fonts)]
    kb_rows.append([{"text": "⬆️ Naya Custom Font Bhejein (.ttf/.otf)", "callback_data": "p2font_upload"}])
    kb_rows.append([{"text": "Default Font (ComicNeue-Bold)", "callback_data": "p2font_default"}])
    n = len(jobs_and_jsons)
    note = f" (yeh font saare **`{n}` chapters** par ek saath apply hoga)" if n > 1 else ""
    send_msg(
        chat_id,
        f"🔡 **Master JSON match ho gayi (`{n}` chapters)!**\nAb ek baar dialogue font chunein{note}:",
        reply_markup={"inline_keyboard": kb_rows}
    )

def _chapter_count_kb(prefix):
    rows, row = [], []
    for c in CHAPTER_COUNTS:
        row.append({"text": str(c), "callback_data": f"{prefix}_{c}"})
        if len(row) == 4:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    return {"inline_keyboard": rows}

# ================= Update Handlers =================
def handle_message(msg):
    chat_id = msg["chat"]["id"]
    uid = msg.get("from", {}).get("id")
    text = (msg.get("text") or "").strip()

    if text.startswith("/start"):
        if not is_authorized(uid):
            send_msg(chat_id, f"⛔ Unauthorized! Aapka User ID `{uid}` hai.\nIse GitHub Secrets ke `AUTHORIZED_USERS` mein daalein.")
            return
        send_msg(
            chat_id,
            "⚡ **@Manganangabot (v3 Pro — Auto Kaggle GPU) Online!** ⚡\n\n"
            "👉 `/translate` — Chapters ki sankhya chunein (**1, 2, 3, 5, 10, 20, 30, 50**) aur ZIP/PDF bhejein.\n"
            "👉 `/useclean` — Manual Colab/Kaggle clean ZIPs upload karein.\n"
            "⚙️ `/settings` — Language, Format, Multi-Fonts, Source, aur Resolution set karein.\n"
            "🛑 `/cancel` — Current job & temp files clear karein."
        )
        return

    if not is_authorized(uid):
        return

    if text.startswith("/settings"):
        cfg = get_cfg(uid)
        kb = {"inline_keyboard": [
            [{"text": f"🌐 Target: {cfg['target_lang']}", "callback_data": "menu_lang"}],
            [{"text": f"📦 Output: .{cfg['output_format'].upper()}", "callback_data": "menu_out"}],
            [{"text": f"🔡 Dialogue Font: {cfg.get('font_name') or 'Default'}", "callback_data": "menu_font_dialogue"}],
            [{"text": f"💥 Shout Font: {cfg.get('shout_font_name') or 'Same as Dialogue'}", "callback_data": "menu_font_shout"}],
            [{"text": f"🖥 System Font: {cfg.get('system_font_name') or 'Auto Clean Sans'}", "callback_data": "menu_font_system"}],
            [{"text": f"🔤 UPPERCASE (Bubbles): {'ON' if cfg.get('upper_case') else 'OFF'}", "callback_data": "toggle_upper"}],
            [{"text": f"⚡ Speed/Quality: {cfg.get('resize_limit', 1600)}px", "callback_data": "toggle_res"}],
            [{"text": f"📖 Source: {cfg.get('source_lang', 'auto').upper()}", "callback_data": "toggle_src"}],
            [{"text": f"🧠 Cleaning Mode: {cfg.get('clean_mode', 'cpu').upper()}", "callback_data": "toggle_clean_mode"}],
        ]}
        send_msg(chat_id, "🛠 **Bot Settings**", reply_markup=kb)

    elif text.startswith("/translate"):
        pending_files.pop(uid, None)
        kb = {"inline_keyboard": [
            [{"text": "⚡ GPU Mode (Auto Kaggle GPU — Fast)", "callback_data": "tmode_gpu"}],
            [{"text": "🖥️ CPU Mode (Bot Khud Clean Karega — Unlimited)", "callback_data": "tmode_cpu"}],
        ]}
        send_msg(
            chat_id,
            "⚙️ **Cleaning Mode chunein:**\n\n"
            "• **GPU Mode:** Bot khud background mein Kaggle T4 GPU se text clean karwayega (agar Kaggle secrets set hain).\n"
            "• **CPU Mode:** Bot khud GitHub CPU (smart white/black fast fill + ONNX LaMa) se text remove + clean karega.",
            reply_markup=kb
        )

    elif text.startswith("/useclean"):
        jobs = batch_jobs.get(uid)
        if not jobs:
            send_msg(chat_id, "⚠️ Pehle `/translate` se Pass 1 complete karein.")
            return
        clean_collector[uid] = {"expected_count": None, "files": [], "collecting": False}
        send_msg(chat_id, "📊 **Kitni Colab/Kaggle clean ZIPs bhej rahe hain?**", reply_markup=_chapter_count_kb("ccount"))

    elif text.startswith("/cancel"):
        pending_files.pop(uid, None)
        batch_jobs.pop(uid, None)
        clean_collector.pop(uid, None)
        awaiting_master.pop(uid, None)
        pending_pass2.pop(uid, None)
        font_upload_slot.pop(uid, None)
        _safe_cleanup(str(BASE_STAGING / str(uid)))
        send_msg(chat_id, "✅ Saara session, queue, aur workspace temp files clear kar di gayi.")

    elif "document" in msg or "photo" in msg:
        doc = msg.get("document")
        if doc:
            fname = doc.get("file_name", "file.bin")
            fid = doc["file_id"]
            fsize = int(doc.get("file_size") or 0)

            if fsize > TG_MAX_DL_BYTES:
                mb = fsize / (1024 * 1024)
                send_msg(
                    chat_id,
                    f"⚠️ **`{fname}`** (`{mb:.1f} MB`) Telegram Bot API ki **~20 MB** download limit se bada hai.\n"
                    f"Ise **18 MB ke andar** split/compress karke dobara bhejein."
                )
                return

            if fname.lower().endswith((".ttf", ".otf")):
                dest = FONTS_DIR / fname
                download_tg_file(fid, str(dest))
                cfg = get_cfg(uid)
                slot = font_upload_slot.pop(uid, "dialogue")
                if slot == "shout":
                    cfg["shout_font_name"] = fname
                    slot_label = "Shout Font"
                elif slot == "system":
                    cfg["system_font_name"] = fname
                    slot_label = "System/Narration Font"
                else:
                    cfg["font_name"] = fname
                    slot_label = "Dialogue Font"
                _save_settings(user_settings)
                p2 = pending_pass2.pop(uid, None)
                if p2:
                    res = send_msg(chat_id, f"✅ Custom font **`{fname}`** save ho gaya!\n🎨 **Pass 2 shuru:** Saare chapters isi font se render ho rahe hain...")
                    threading.Thread(target=run_pass2_batch, args=(chat_id, uid, res.get("message_id"), p2["jobs_and_jsons"]), daemon=True).start()
                else:
                    send_msg(chat_id, f"✅ **{slot_label}** `{fname}` save aur select ho gaya!")
                return

            cc = clean_collector.get(uid)
            if cc and cc.get("collecting") and fname.lower().endswith(".zip"):
                cc["files"].append({"file_id": fid, "name": fname})
                got = len(cc["files"])
                exp = cc["expected_count"]
                if got < exp:
                    send_msg(chat_id, f"✅ Clean ZIP **[{got}/{exp}]** mili (`{fname}`). **`{exp - got}`** aur bhejein — tabhi aage badhega.")
                    return
                cc["collecting"] = False
                jobs = batch_jobs.get(uid, [])
                matched = 0
                for item in cc["files"]:
                    nk = _norm_key(item["name"])
                    target_job = next((j for j in jobs if j["norm_key"] == nk), None)
                    if not target_job and matched < len(jobs):
                        target_job = jobs[matched]
                    if target_job:
                        c_zip = os.path.join(target_job["job_dir"], "colab_clean.zip")
                        c_dir = os.path.join(target_job["job_dir"], "colab_clean_pages")
                        os.makedirs(c_dir, exist_ok=True)
                        download_tg_file(item["file_id"], c_zip)
                        extract_zip(c_zip, c_dir)
                        _safe_cleanup(c_zip)
                        target_job["clean_dir"] = c_dir
                        matched += 1
                clean_collector.pop(uid, None)
                send_msg(chat_id, f"✅ **`{matched}` Clean ZIPs** exact chapter naam se match hokar save ho gayi!\nAb apni **1 translated `ALL_CHAPTERS_translate.json`** file bhej dein.")
                return

            if fname.lower().endswith(".json") and awaiting_master.get(uid):
                jobs = batch_jobs.get(uid, [])
                if not jobs:
                    send_msg(chat_id, "⚠️ Koi active Pass 1 job nahi mila.")
                    return
                master_dl = str(BASE_STAGING / str(uid) / "master_translated.json")
                download_tg_file(fid, master_dl)
                try:
                    data = json.loads(Path(master_dl).read_text(encoding="utf-8"))
                except Exception as e:
                    send_msg(chat_id, f"❌ JSON read error: `{str(e)[:200]}`")
                    return

                chapters_map = data.get("chapters")
                norm_chapters = {_norm_key(k): v for k, v in chapters_map.items()} if isinstance(chapters_map, dict) else {}

                jobs_and_jsons = []
                for job in jobs:
                    bname = job["base_name"]
                    if isinstance(chapters_map, dict):
                        ch_obj = chapters_map.get(bname) or norm_chapters.get(job["norm_key"])
                        if not ch_obj:
                            send_msg(chat_id, f"⚠️ Master JSON mein chapter **`{bname}`** nahi mila — skip kiya gaya.")
                            continue
                        single_payload = {"pages": ch_obj.get("pages", ch_obj)}
                    else:
                        single_payload = {"pages": data.get("pages", data)}

                    j_path = os.path.join(job["work_dir"], "translated.json")
                    Path(j_path).write_text(json.dumps(single_payload, ensure_ascii=False, indent=2), encoding="utf-8")
                    jobs_and_jsons.append((job, j_path))

                if not jobs_and_jsons:
                    send_msg(chat_id, "❌ Master JSON se koi bhi chapter match nahi hua.")
                    return

                awaiting_master.pop(uid, None)
                _ask_font_once(chat_id, uid, jobs_and_jsons)
                return
        else:
            photos = msg.get("photo", [])
            fid = photos[-1]["file_id"]
            fname = f"photo_{msg.get('message_id', 0)}.jpg"

        q = pending_files.get(uid)
        if not q or not q.get("collecting"):
            send_msg(chat_id, "ℹ️ Pehle `/translate` daba kar chapter count select karein.")
            return
        q["files"].append({"file_id": fid, "name": fname})
        got = len(q["files"])
        exp = q["expected_count"]
        if got < exp:
            send_msg(chat_id, f"✅ Chapter **[{got}/{exp}]** mila (`{fname}`). **`{exp - got}`** aur bhejein — tabhi aage ka process shuru hoga.")
            return
        q["collecting"] = False
        items = list(q["files"])
        mode = q["mode"]
        pending_files.pop(uid, None)
        res = send_msg(chat_id, f"🚀 **Saare `{exp}` chapters mil gaye!** Pass 1 shuru ho raha hai...")
        threading.Thread(target=run_pass1_batch, args=(chat_id, uid, res.get("message_id"), mode, items), daemon=True).start()

def _show_font_menu(chat_id, msg_id, slot: str):
    fonts = list_fonts()
    titles = {
        "dialogue": "🔡 **Dialogue Font** select karein:",
        "shout": "💥 **Shout / Action Font** select karein:",
        "system": "🖥 **System / Narration Font** select karein:",
    }
    reset_lbl = {
        "dialogue": "Default (ComicNeue-Bold)",
        "shout": "Same as Dialogue Font",
        "system": "Auto Clean Sans (DejaVuSans-Bold)",
    }
    kb_rows = [[{"text": f"🔡 {f}", "callback_data": f"setfont_{slot}_{i}"}] for i, f in enumerate(fonts)]
    kb_rows.append([{"text": reset_lbl[slot], "callback_data": f"setfont_{slot}_default"}])
    kb_rows.append([{"text": "⬆️ Upload New Font (.ttf/.otf)", "callback_data": f"upfont_{slot}"}])
    edit_msg(chat_id, msg_id, titles[slot], reply_markup={"inline_keyboard": kb_rows})

def handle_callback(query):
    cb_id = query["id"]
    uid = query["from"]["id"]
    data = query.get("data", "")
    msg = query.get("message", {})
    chat_id = msg.get("chat", {}).get("id")
    msg_id = msg.get("message_id")
    answer_cb(cb_id)

    if not is_authorized(uid):
        return
    cfg = get_cfg(uid)

    if data.startswith("tmode_"):
        mode_choice = data.split("_", 1)[1]
        cfg["clean_mode"] = mode_choice
        _save_settings(user_settings)
        label = "GPU Mode (Auto Kaggle GPU Cleaning)" if mode_choice == "gpu" else "CPU Mode (Full Auto-Clean)"
        edit_msg(chat_id, msg_id, f"✅ **{label}** selected!\n\n📊 **Kitne chapters process karne hain?**", reply_markup=_chapter_count_kb("tcount"))

    elif data == "toggle_src":
        order = ["en", "auto", "ko", "ja", "zh"]
        cur = cfg.get("source_lang", "auto")
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "en"
        cfg["source_lang"] = nxt
        _save_settings(user_settings)
        names = {"en": "English (Fastest)", "auto": "Auto Detect", "ko": "Korean", "ja": "Japanese", "zh": "Chinese"}
        edit_msg(chat_id, msg_id, f"✅ Source Language set to **{names.get(nxt, nxt)}**.")

    elif data == "toggle_clean_mode":
        cur = cfg.get("clean_mode", "cpu")
        nxt = "gpu" if cur == "cpu" else "cpu"
        cfg["clean_mode"] = nxt
        _save_settings(user_settings)
        label = "GPU (Auto Kaggle GPU Cleaning)" if nxt == "gpu" else "CPU (Bot Auto-Clean)"
        edit_msg(chat_id, msg_id, f"✅ Default Cleaning Mode set to **{label}**.")

    elif data.startswith("tcount_"):
        count = int(data.split("_", 1)[1])
        pending_files[uid] = {"mode": "archive", "expected_count": count, "files": [], "collecting": True}
        edit_msg(chat_id, msg_id, f"📥 **`{count}` chapters selected!**\nAb apni saari **`{count}` ZIP / PDF files** bhejein (har file **< 19.5 MB** rakhein). Jab tak poore `{count}` nahi milte, process shuru nahi hoga.")

    elif data.startswith("ccount_"):
        count = int(data.split("_", 1)[1])
        clean_collector[uid] = {"expected_count": count, "files": [], "collecting": True}
        edit_msg(chat_id, msg_id, f"📤 **`{count}` Clean ZIPs selected!**\nAb apni **`{count}` clean `.zip` files** bhejein.")

    elif data == "menu_lang":
        kb = {"inline_keyboard": [[{"text": l, "callback_data": f"lang_{v}"}] for l, v in TARGET_LANGS]}
        edit_msg(chat_id, msg_id, "🌐 **Target Language choose karein:**", reply_markup=kb)

    elif data.startswith("lang_"):
        cfg["target_lang"] = data.split("_", 1)[1]
        _save_settings(user_settings)
        edit_msg(chat_id, msg_id, f"✅ Target language set to **{cfg['target_lang']}**.")

    elif data == "menu_out":
        kb = {"inline_keyboard": [[{"text": l, "callback_data": f"out_{c}"}] for l, c in OUTPUT_FORMATS]}
        edit_msg(chat_id, msg_id, "📦 **Output Format choose karein:**", reply_markup=kb)

    elif data.startswith("out_"):
        cfg["output_format"] = data.split("_", 1)[1]
        _save_settings(user_settings)
        edit_msg(chat_id, msg_id, f"✅ Output format set to **.{cfg['output_format'].upper()}**.")

    elif data in ("menu_font", "menu_font_dialogue"):
        _show_font_menu(chat_id, msg_id, "dialogue")

    elif data == "menu_font_shout":
        _show_font_menu(chat_id, msg_id, "shout")

    elif data == "menu_font_system":
        _show_font_menu(chat_id, msg_id, "system")

    elif data.startswith("upfont_"):
        slot = data.split("_", 1)[1]
        font_upload_slot[uid] = slot
        edit_msg(chat_id, msg_id, f"📤 **Apni `.ttf` ya `.otf` font file ({slot}) abhi chat mein bhej dein.**")

    elif data.startswith("setfont_"):
        parts = data.split("_")
        if len(parts) == 3:
            slot, choice = parts[1], parts[2]
        else:
            slot, choice = "dialogue", parts[1]
        key_map = {"dialogue": "font_name", "shout": "shout_font_name", "system": "system_font_name"}
        cfg_key = key_map.get(slot, "font_name")
        fonts = list_fonts()
        if choice == "default":
            cfg[cfg_key] = None
            _save_settings(user_settings)
            edit_msg(chat_id, msg_id, f"✅ **{slot.title()} Font** reset to default.")
        else:
            idx = int(choice)
            if 0 <= idx < len(fonts):
                cfg[cfg_key] = fonts[idx]
                _save_settings(user_settings)
                edit_msg(chat_id, msg_id, f"✅ **{slot.title()} Font** set to **`{fonts[idx]}`**.")

    elif data == "p2font_upload":
        if uid not in pending_pass2:
            edit_msg(chat_id, msg_id, "⚠️ Pass 2 request expire ho gayi.")
            return
        font_upload_slot[uid] = "dialogue"
        edit_msg(chat_id, msg_id, "📤 **Apni `.ttf` ya `.otf` font file abhi bhej dein.**\nSabhi chapters isi font se render honge.")

    elif data.startswith("p2font_"):
        p2 = pending_pass2.pop(uid, None)
        if not p2:
            edit_msg(chat_id, msg_id, "⚠️ Pass 2 request expire ho gayi.")
            return
        fonts = list_fonts()
        choice = data.split("_", 1)[1]
        if choice == "default":
            cfg["font_name"] = None
        else:
            idx = int(choice)
            if 0 <= idx < len(fonts):
                cfg["font_name"] = fonts[idx]
        _save_settings(user_settings)
        chosen = cfg.get("font_name") or "ComicNeue-Bold (Default)"
        edit_msg(chat_id, msg_id, f"🎨 **Pass 2 shuru:** Font **`{chosen}`** ke saath saare `{len(p2['jobs_and_jsons'])}` chapters render ho rahe hain...")
        threading.Thread(target=run_pass2_batch, args=(chat_id, uid, msg_id, p2["jobs_and_jsons"]), daemon=True).start()

    elif data == "toggle_upper":
        cfg["upper_case"] = not cfg.get("upper_case", True)
        _save_settings(user_settings)
        edit_msg(chat_id, msg_id, f"✅ UPPERCASE text (speech bubbles) ab **{'ON' if cfg['upper_case'] else 'OFF'}** hai.")

    elif data == "toggle_res":
        cur = int(cfg.get("resize_limit", 1600))
        nxt = 1280 if cur == 1600 else (2048 if cur == 1280 else 1600)
        cfg["resize_limit"] = nxt
        _save_settings(user_settings)
        label = "Fast" if nxt == 1280 else ("Balanced" if nxt == 1600 else "Sharp HQ")
        edit_msg(chat_id, msg_id, f"✅ Cleaning Resolution set to **{nxt}px ({label})**.")

# ================= Main Polling Loop =================
if __name__ == "__main__":
    me = tg_call("getMe")
    print(f"[BOOT] getMe: {me}", flush=True)
    wh = tg_call("deleteWebhook", {"drop_pending_updates": False})
    print(f"[BOOT] deleteWebhook: {wh}", flush=True)

    offset = 0
    while True:
        try:
            r = requests.get(
                f"{API}/getUpdates",
                params={"offset": offset, "timeout": 30},
                timeout=35,
            ).json()
            if not r.get("ok"):
                print(f"[API ERR] {r}", flush=True)
                time.sleep(3)
                continue

            for upd in r.get("result", []):
                offset = upd["update_id"] + 1
                if "message" in upd:
                    handle_message(upd["message"])
                elif "callback_query" in upd:
                    handle_callback(upd["callback_query"])
        except Exception as e:
            print(f"[LOOP ERR] {e}", flush=True)
            time.sleep(3)
