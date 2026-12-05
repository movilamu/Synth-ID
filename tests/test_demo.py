import pytest
import torch

gr = pytest.importorskip("gradio")

from demo import lab as app  # noqa: E402
from eval.data import SyntheticImages  # noqa: E402
from eval.transforms import to_pil  # noqa: E402


@pytest.fixture(scope="module")
def protected():
    img = to_pil(SyntheticImages(1, 72)[0][:, :70, :] )  # 72x70 -> cropped to 72x64
    return app.do_protect(img, 8, app.STUB, True)


def test_build_ui():
    assert isinstance(app.build_ui(), gr.Blocks)


def test_protect_outputs(protected):
    prot, delta, table, path, state = protected
    assert prot.size == (72, 64) and delta.size == (72, 64)
    assert state["x"].shape == (64, 72, 3) and state["xa"].dtype.name == "uint8"
    assert int(abs(state["xa"].astype(int) - state["x"].astype(int)).max()) <= 8
    assert path.endswith(".png") and "PSNR (dB)" in set(table["metric"])


def test_attack_and_survival(protected):
    state = protected[-1]
    a_orig, a_prot, table = app.do_attack(state, "jpeg_q75", False)
    assert a_orig.size == a_prot.size == (72, 64) and len(table) == 3
    assert app.do_survival(state, False) is not None


def test_requires_state():
    with pytest.raises(gr.Error):
        app.do_attack(None, "jpeg_q75", False)


def test_prepare_crops_to_multiple_of_8():
    t = app.prepare(to_pil(torch.rand(3, 700, 1030)))
    assert t.shape[1] % 8 == 0 and t.shape[2] % 8 == 0 and max(t.shape[1:]) <= 512


def test_product_app_returns_same_resolution(tmp_path, monkeypatch):
    from PIL import Image
    from demo import app as product
    monkeypatch.setenv("SYNTHID_HOME", str(tmp_path / "vault"))
    product._VAULT.clear()
    monkeypatch.setitem(product.CFG, "synthid", {**product.CFG.get("synthid", {}), "disrupt": "off", "voice_disrupt": "off"})
    src = tmp_path / "photo.png"
    to_pil(SyntheticImages(1, 200)[0][:, :, :152]).save(src)          # 152x200, odd aspect
    path, status = product.protect(str(src), "me", progress=lambda *a, **k: None)
    assert path.endswith("photo.protected.png") and Image.open(path).size == (152, 200)
    assert "Protected" in status
