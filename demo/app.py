"""Synth-ID Protect: upload a photo, press Protect, get the protected photo back.

    python demo/app.py [--port 7860] [--share] [--preset fast|pipeline]

Runs the full image pipeline (synthid.protect_file): owner-ID watermark + AI disruption.
The default preset is ``fast`` so a photo finishes in about a minute on a laptop GPU; the
heavier ``pipeline`` preset is several times slower. Video and audio: ``python -m synthid
protect`` or ``python demo/lab.py``.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402

from synthid import Settings, Vault, protect_file  # noqa: E402
from synthid.config import load  # noqa: E402
from synthid.pipeline import _want_disrupt, get_image_disruptor  # noqa: E402
from synthid.router import detect_modality  # noqa: E402

CFG = load()
STATE = {"preset": "fast"}
_VAULT = {}


def _vault() -> Vault:
    if "v" not in _VAULT:
        _VAULT["v"] = Vault()
    return _VAULT["v"]


def protect(path, owner, progress=gr.Progress()):
    if not path:
        raise gr.Error("Add a photo first.")
    src = Path(path)
    try:
        modality, _ = detect_modality(src)
    except Exception:
        modality = None
    if modality != "image":
        raise gr.Error("That file isn't a supported photo (JPEG, PNG, WebP, BMP or TIFF).")

    st = Settings.from_config(CFG, preset=STATE["preset"])
    progress(0, desc="Loading model…")
    dis = get_image_disruptor(st, CFG) if _want_disrupt(st, "image") else None
    if dis is not None:
        dis.on_tile = lambda k, n: progress(k / n, desc=f"Protecting… {k}/{n}")

    work = Path(tempfile.mkdtemp(prefix="synthid_")) / src.name
    shutil.copy(src, work)
    t0 = time.time()
    try:
        rep = protect_file(work, (owner or "").strip() or "Synth-ID user",
                           settings=st, vault=_vault(), cfg=CFG)
    except Exception as e:
        raise gr.Error(f"Protection failed: {type(e).__name__}: {e}")
    finally:
        if dis is not None:
            dis.on_tile = None
        work.unlink(missing_ok=True)

    ok = rep.get("self_verify", {}).get("detected")
    status = f"{'✓ Protected' if ok else '⚠ Protected, but the watermark did not verify'} · {time.time() - t0:.0f} s"
    return rep["output"], status


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Synth-ID Protect") as ui:
        gr.Markdown("## Synth-ID Protect")
        with gr.Row(equal_height=True):
            inp = gr.Image(label="Original", type="filepath", image_mode=None,
                           sources=["upload", "clipboard"], height=460)
            out = gr.Image(label="Protected", type="filepath", interactive=False,
                           buttons=["download", "fullscreen"], height=460)
        with gr.Row():
            owner = gr.Textbox(show_label=False, placeholder="Owner name (optional)", scale=3, container=False)
            go = gr.Button("Protect", variant="primary", scale=1)
        status = gr.Markdown()
        go.click(protect, [inp, owner], [out, status])
        inp.clear(lambda: (None, ""), None, [out, status])
    return ui


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    ap.add_argument("--preset", default="fast", help="configs/protect/<preset>.json (default: fast)")
    a = ap.parse_args(argv)
    STATE["preset"] = a.preset
    build_ui().queue(default_concurrency_limit=1).launch(
        server_name=a.host, server_port=a.port, share=a.share, show_error=True)


if __name__ == "__main__":
    main()
