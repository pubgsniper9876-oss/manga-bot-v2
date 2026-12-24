import os, json, time, shutil, subprocess
from pathlib import Path

def _ensure_kaggle_auth():
    user = os.environ.get("KAGGLE_USERNAME", "").strip()
    key = os.environ.get("KAGGLE_KEY", "").strip()
    if not user or not key:
        raise RuntimeError("KAGGLE_USERNAME ya KAGGLE_KEY GitHub Secrets mein missing hai!")
    kdir = Path.home() / ".kaggle"
    kdir.mkdir(parents=True, exist_ok=True)
    kfile = kdir / "kaggle.json"
    kfile.write_text(json.dumps({"username": user, "key": key}))
    os.chmod(kfile, 0o600)
    return user

def run_kaggle_gpu_clean(input_file: str, notebook_path: str, work_dir: str, timeout_sec: int = 900) -> str:
    """
    Uploads input_file to Kaggle, waits for dataset readiness, pushes notebook_path with GPU enabled,
    waits for completion, and returns path to downloaded *_cleaned.zip.
    """
    username = _ensure_kaggle_auth()
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)

    slug = f"manga-gpu-job-{int(time.time())}"
    ds_dir = work / "ds"
    kn_dir = work / "kn"
    out_dir = work / "out"
    for d in (ds_dir, kn_dir, out_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    # 1. Prepare & upload input dataset
    shutil.copy2(input_file, ds_dir / Path(input_file).name)
    (ds_dir / "dataset-metadata.json").write_text(json.dumps({
        "title": slug,
        "id": f"{username}/{slug}",
        "licenses": [{"name": "CC0-1.0"}],
    }))
    subprocess.run(["kaggle", "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], check=True)

    # Wait briefly for Kaggle to finish indexing the new dataset before attaching to kernel
    time.sleep(15)

    # 2. Prepare & push GPU kernel
    kernel_id = f"{username}/{slug}-clean"
    shutil.copy2(notebook_path, kn_dir / "runner.ipynb")
    (kn_dir / "kernel-metadata.json").write_text(json.dumps({
        "id": kernel_id,
        "title": f"{slug}-clean",
        "code_file": "runner.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{username}/{slug}"],
        "competition_sources": [],
        "kernel_sources": [],
    }))
    subprocess.run(["kaggle", "kernels", "push", "-p", str(kn_dir)], check=True)

    # 3. Poll status until complete
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        res = subprocess.run(
            ["kaggle", "kernels", "status", kernel_id],
            capture_output=True, text=True
        )
        status_txt = (res.stdout + " " + res.stderr).lower()
        if "complete" in status_txt:
            break
        if "error" in status_txt or "fail" in status_txt or "cancel" in status_txt:
            raise RuntimeError(f"Kaggle GPU kernel failed: {res.stdout or res.stderr}")
        time.sleep(15)
    else:
        raise TimeoutError("Kaggle GPU job timed out.")

    # 4. Download output *_cleaned.zip
    subprocess.run(["kaggle", "kernels", "output", kernel_id, "-p", str(out_dir)], check=True)
    zips = sorted(out_dir.glob("*_cleaned.zip"))
    if not zips:
        raise FileNotFoundError(f"Output mein koi *_cleaned.zip nahi mili: {list(out_dir.iterdir())}")
    return str(zips[0])
