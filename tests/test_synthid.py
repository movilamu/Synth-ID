"""End-to-end tests of the integrated pipeline that need no torch / no model downloads.
Run: python -m pytest tests/test_synthid.py -q   (ffmpeg tests skip if ffmpeg is missing)"""
import io
import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from synthid import payload, wm_audio, wm_image
from synthid.pipeline import Settings, protect_file, protect_image_array, verify_file
from synthid.router import detect_modality
from synthid.vault import Vault

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
KEY = bytes(range(32))
TAG = 0xA5C3F00D


def natural_image(h=384, w=448, seed=0):
    """Photo-like test image: 1/f noise texture + smooth shading + hard-edged shapes."""
    g = np.random.default_rng(seed)
    f = np.fft.fftfreq(h)[:, None] ** 2 + np.fft.fftfreq(w)[None, :] ** 2
    spec = (g.standard_normal((h, w)) + 1j * g.standard_normal((h, w))) / np.maximum(f, 1e-4) ** 0.9
    tex = np.real(np.fft.ifft2(spec))
    tex = (tex - tex.mean()) / tex.std()
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([120 + 30 * tex + 40 * np.sin(xx / 70.0 + c) + 30 * (yy / h) for c in range(3)], -1)
    img[h // 4: h // 2, w // 5: w // 2] = [200, 90, 60]          # flat region (sky / skin)
    return np.clip(img, 0, 255).astype(np.uint8)


def speechlike(seconds=12.0, sr=22050, seed=0):
    g = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 150 + 40 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    voiced = sum(np.sin(k * phase) / k for k in range(1, 30))
    syll = np.clip(np.sin(2 * np.pi * 3.5 * t), 0, None) ** 0.5           # ~4 syllables / s, gaps
    x = 0.2 * syll * voiced + 0.01 * g.standard_normal(len(t))
    return (x / np.abs(x).max() * 0.6).astype(np.float32)[:, None], sr


def jpeg(a, q, scale=1.0):
    im = Image.fromarray(a)
    if scale != 1.0:
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.BICUBIC)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))


@pytest.fixture
def vault(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNTHID_HOME", str(tmp_path / "vault"))
    monkeypatch.delenv("SYNTHID_WM_KEY", raising=False)
    return Vault()


# ----------------------------------------------------------------------------- payload / ECC

def test_payload_roundtrip_and_error_correction():
    code = payload.encode_owner(TAG)
    assert len(code) == payload.N_CODED == 108
    soft = 2.0 * code - 1.0
    assert payload.decode_owner(soft)[0] == TAG
    g = np.random.default_rng(0)
    ok = 0
    for _ in range(100):                                          # 5 hard flips (4.6 %) + soft noise
        noisy = soft.copy()
        noisy[g.choice(len(code), 5, replace=False)] *= -1
        noisy += 0.4 * g.standard_normal(len(code))
        ok += payload.decode_owner(noisy)[0] == TAG
    assert ok >= 95


def test_payload_crc_rejects_noise():
    g = np.random.default_rng(1)
    hits = sum(payload.decode_owner(g.standard_normal(payload.N_CODED))[0] is not None for _ in range(200))
    assert hits == 0


# ----------------------------------------------------------------------------- image watermark

@pytest.fixture(scope="module")
def marked():
    x = natural_image()
    return x, wm_image.embed(x, TAG, KEY, 3.0)


def test_image_wm_budget_and_quality(marked):
    x, xw = marked
    assert np.abs(xw.astype(int) - x.astype(int)).max() <= 3
    mse = np.mean((xw.astype(float) - x) ** 2)
    assert 10 * np.log10(255 ** 2 / mse) > 38


@pytest.mark.parametrize("attack", [
    lambda a: a,
    lambda a: jpeg(a, 30),
    lambda a: jpeg(a, 75, 0.75),
    lambda a: jpeg(a, 70)[37:37 + 300, 51:51 + 330],              # crop + JPEG
    lambda a: jpeg(jpeg(jpeg(a, 85, 0.8), 80, 0.9), 75),          # re-upload chain
    lambda a: np.asarray(Image.fromarray(a).resize((560, 480), Image.BICUBIC)),  # upscale 1.25
], ids=["none", "jpeg30", "resize0.75+jpeg75", "crop+jpeg70", "reupload_x3", "upscale1.25"])
def test_image_wm_survives(marked, attack):
    _, xw = marked
    r = wm_image.detect(attack(xw), KEY)
    assert r["detected"] and r["owner_tag"] == TAG, r


def test_image_wm_no_false_positive(marked):
    x, xw = marked
    assert not wm_image.detect(x, KEY)["detected"]
    assert not wm_image.detect(xw, bytes(32))["detected"]        # wrong key


def test_magnified_grid_for_large_media():
    assert wm_image.embed_scale(600, 512) == 1
    assert wm_image.embed_scale(3000, 4000) == 6
    x = natural_image(768, 896, seed=2)
    xw = wm_image.embed(x, TAG, KEY, 3.0, k=2)
    r = wm_image.detect(jpeg(xw, 70, 0.5), KEY)                   # platform downscale
    assert r["detected"] and r["owner_tag"] == TAG and abs(r["scale"] - 1.0) < 0.05
    big = natural_image(1536, 1792, seed=8)                       # x3 grid, verified at native size
    bw = wm_image.embed(big, TAG, KEY, 3.0)
    for f in (1.0, 0.25):
        r = wm_image.detect(jpeg(bw, 75, f), KEY)
        assert r["detected"] and r["owner_tag"] == TAG and abs(r["scale"] - 3 * f) < 0.1 * 3 * f, (f, r)


# ----------------------------------------------------------------------------- audio watermark

@pytest.fixture(scope="module")
def voice():
    x, sr = speechlike()
    return x, sr, wm_audio.embed(x, sr, TAG, KEY)


def test_audio_wm_detect_and_quality(voice):
    x, sr, xw = voice
    snr = 10 * np.log10((x ** 2).sum() / ((xw - x) ** 2).sum())
    assert snr > 30
    r = wm_audio.detect(xw, sr, KEY)
    assert r["detected"] and r["owner_tag"] == TAG
    assert not wm_audio.detect(x, sr, KEY)["detected"]


def test_audio_wm_phone_band_and_cut(voice):
    from scipy import signal
    _, sr, xw = voice
    y8 = signal.resample_poly(xw[:, 0], 8000, sr)                 # 8 kHz telephone rate
    b, a = signal.butter(4, [300, 3400], btype="band", fs=8000)
    y8 = signal.lfilter(b, a, y8)
    assert wm_audio.detect(y8, 8000, KEY)["owner_tag"] == TAG
    cut = xw[int(2.3 * sr): int(9.0 * sr)]                        # arbitrary cut
    assert wm_audio.detect(cut, sr, KEY)["owner_tag"] == TAG


# ----------------------------------------------------------------------------- vault

def test_vault_records_encrypted_and_deletable(vault):
    r = vault.add("alice", "image", "ab" * 32, seed=7, retention_days=1)
    assert r["_stored_bytes"] < 1024
    raw = vault.records_path.read_text()
    assert "alice" not in raw and "ab" * 32 not in raw            # ciphertext only
    assert vault.find(owner_tag=vault.owner_tag("Alice"))[0]["id"] == r["id"]
    vault.add("bob", "audio", "cd" * 32, seed=1, retention_days=-1)  # already expired
    assert [x["owner"] for x in vault.records()] == ["alice"]
    assert vault.purge_expired() == 1
    assert vault.delete(owner="alice") == 1 and vault.records() == []


def test_vault_key_is_stable(tmp_path):
    a, b = Vault(tmp_path), Vault(tmp_path)
    assert a.wm_key == b.wm_key and a.owner_tag("x") == b.owner_tag("x")
    assert Vault(tmp_path / "other").wm_key != a.wm_key


# ----------------------------------------------------------------------------- pipeline

class NoiseDisruptor:
    """Stand-in for the PGD disruptor (same .perturbation contract), no torch needed."""

    def perturbation(self, rgb, eps_255, mask=None, seed=0):
        g = np.random.default_rng(seed)
        d = ndimage.gaussian_filter(g.standard_normal(rgb.shape), (1.5, 1.5, 0))
        d = d / np.abs(d).max() * eps_255
        return (d * (mask[..., None] if mask is not None else 1)).astype(np.float32)


def test_total_budget_with_disruption_and_survival():
    x = natural_image(seed=3)
    st = Settings(eps_255=10, wm_strength_255=3)
    res = protect_image_array(x, TAG, KEY, st, NoiseDisruptor(), seed=1)
    out = res["rgb"]
    assert res["disrupted"] and res["eps_disrupt_255"] == 7
    assert np.abs(out.astype(int) - x.astype(int)).max() <= 10
    r = wm_image.detect(jpeg(out, 60), KEY)
    assert r["detected"] and r["owner_tag"] == TAG


def test_protect_and_verify_image_file(tmp_path, vault):
    src = tmp_path / "photo.jpg"
    Image.fromarray(natural_image(seed=4)).save(src, quality=90)
    st = Settings(disrupt="off", delete_original=True)
    rep = protect_file(src, "Kamesh", settings=st, vault=vault, cfg={})
    out = tmp_path / "photo.protected.jpg"
    assert out.exists() and not src.exists() and rep["original_deleted"]
    assert rep["codec_aware"] and abs(rep["size_delta_pct"]) < 5
    assert rep["self_verify"]["owner_tag"] == vault.owner_tag("Kamesh")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["photo.protected.jpg", "vault"]  # no sidecar
    v = verify_file(out, vault=vault)
    assert v["owners"] == ["Kamesh"] and v["exact_file_record"] == rep["record_id"]
    Image.fromarray(jpeg(np.asarray(Image.open(out)), 50, 0.75)).save(tmp_path / "reup.png")
    v2 = verify_file(tmp_path / "reup.png", vault=vault)
    assert v2["owners"] == ["Kamesh"] and v2["exact_file_record"] is None


def test_router_sniffs_content_not_extension(tmp_path):
    p = tmp_path / "actually_png.jpg"
    Image.fromarray(natural_image(64, 64)).save(p, format="PNG")
    assert detect_modality(p) == ("image", "PNG")


@needs_ffmpeg
def test_protect_and_verify_audio_file(tmp_path, vault):
    from synthid.media_io import write_audio
    x, sr = speechlike(14, 44100)
    src = tmp_path / "voice.mp3"
    write_audio(src, np.repeat(x, 2, 1), sr, bit_rate=128000)
    assert detect_modality(src)[0] == "audio"
    rep = protect_file(src, "Kamesh", settings=Settings(disrupt="off", voice_disrupt="off"), vault=vault, cfg={})
    assert rep["self_verify"]["detected"] and rep["snr_db"] > 30
    low = tmp_path / "low.opus"
    subprocess.run(["ffmpeg", "-v", "error", "-i", rep["output"], "-c:a", "libopus", "-b:a", "24k", str(low)], check=True)
    assert verify_file(low, vault=vault)["owners"] == ["Kamesh"]


@needs_ffmpeg
def test_protect_and_verify_video_with_audio(tmp_path, vault):
    from synthid.media_io import write_audio
    src, still, wav = tmp_path / "clip.mp4", tmp_path / "f.png", tmp_path / "v.wav"
    Image.fromarray(natural_image(480, 640, seed=5)).save(still)
    x, sr = speechlike(10, 44100, seed=2)
    write_audio(wav, x, sr)
    subprocess.run(["ffmpeg", "-v", "error", "-loop", "1", "-i", str(still), "-i", str(wav), "-filter_complex",
                    "[0:v]scale=800:-2,crop=640:480:'40+40*sin(t)':20,format=yuv420p[v]",
                    "-map", "[v]", "-map", "1:a", "-t", "10", "-r", "25", "-c:v", "libx264", "-crf", "20",
                    "-c:a", "aac", "-b:a", "128k", str(src)], check=True)
    assert detect_modality(src)[0] == "video"
    rep = protect_file(src, "Kamesh", settings=Settings(disrupt="off", voice_disrupt="off"), vault=vault, cfg={})
    assert rep["frames"] == 250 and rep["self_verify"]["binding"] == "match"
    assert rep["psnr_db_keyframes"] > 38
    re = tmp_path / "re.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", rep["output"], "-c:v", "libx264", "-crf", "26",
                    "-c:a", "libmp3lame", "-b:a", "96k", str(re)], check=True)
    v = verify_file(re, vault=vault)
    assert v["owners"] == ["Kamesh"] and v["binding"] == "match", (v["binding"], v["sync_z"], v["bit_error_rate"], v.get("audio"))
    swapped = tmp_path / "swapped.mp4"                              # face kept, voice replaced
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(re), "-f", "lavfi", "-i", "sine=f=300:d=10",
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", str(swapped)], check=True)
    assert "audio replaced" in verify_file(swapped, vault=vault)["binding"]


@needs_ffmpeg
def test_cli_roundtrip(tmp_path, monkeypatch):
    import sys
    monkeypatch.setenv("SYNTHID_HOME", str(tmp_path / "vault"))
    src = tmp_path / "a.png"
    Image.fromarray(natural_image(256, 256, seed=6)).save(src)
    from synthid.cli import main
    assert main(["protect", str(src), "--owner", "kamesh", "--disrupt", "off"]) == 0
    assert main(["verify", str(tmp_path / "a.protected.png")]) == 0
    assert main(["verify", str(src)]) == 2                         # unprotected: not detected
    assert main(["records", "delete", "--owner", "kamesh"]) == 0
    assert Vault(tmp_path / "vault").records() == []


# ----------------------------------------------------------------------------- browser page keys

def test_web_rng_and_tags_match_the_page():
    """Reference values from web/protect.html's own hashStr / rng, run in Node."""
    assert wm_image._fnv1a("") == 2166136261 and wm_image._fnv1a("a") == 0xE40C292C
    r = wm_image._mulberry32(0)
    assert [round(r(), 10) for _ in range(3)] == [0.2664292087, 0.0003297457, 0.2232720274]
    lay = wm_image.layout(wm_image.DEMO_WEB_KEY)
    assert (lay.bit_of < 0).sum() == wm_image.N_SYNC and set(np.unique(lay.chips)) == {-1.0, 1.0}


def test_verify_reads_browser_marks(tmp_path, vault):
    img = natural_image()
    Image.fromarray(img).save(tmp_path / "src.png")
    protect_file(tmp_path / "src.png", "Alice", tmp_path / "py.png", vault=vault)        # "Alice" known to the vault
    for wk, scheme in ((wm_image.WebKey(vault.wm_key.hex()), "browser"), (wm_image.DEMO_WEB_KEY, "browser-demo")):
        marked = wm_image.embed(img, wm_image.web_owner_tag(wk, "Alice"), wk, 3.0)
        Image.fromarray(marked).save(tmp_path / "b.jpg", "JPEG", quality=70)
        r = verify_file(tmp_path / "b.jpg", vault=vault)
        assert r["detected"] and r["scheme"] == scheme and r["owners"] == ["Alice"], r
    r = verify_file(tmp_path / "py.png", vault=vault)
    assert r["scheme"] == "python" and r["owners"] == ["Alice"]
    Image.fromarray(img).save(tmp_path / "u.jpg", "JPEG", quality=70)
    assert not verify_file(tmp_path / "u.jpg", vault=vault)["detected"]
