from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from docedit.models import trufor as T  # noqa: E402


def _attention(dim=16, heads=2, sr_ratio=2):
    """A stand-in with the same parts as TruFor's SegFormer ``Attention``."""
    torch.manual_seed(0)
    m = SimpleNamespace(
        num_heads=heads,
        scale=(dim // heads) ** -0.5,
        sr_ratio=sr_ratio,
        q=nn.Linear(dim, dim),
        kv=nn.Linear(dim, 2 * dim),
        sr=nn.Conv2d(dim, dim, sr_ratio, sr_ratio),
        norm=nn.LayerNorm(dim),
        proj=nn.Linear(dim, dim),
        proj_drop=nn.Identity(),
    )
    return m


def _original(self, x, H, W):
    """TruFor's ``Attention.forward`` (commit ae54475), in eval mode."""
    B, N, C = x.shape
    q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
    if self.sr_ratio > 1:
        x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
        x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
        x_ = self.norm(x_)
        kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads)
    else:
        kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads)
    k, v = kv.permute(2, 0, 3, 1, 4)
    attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
    return self.proj((attn @ v).transpose(1, 2).reshape(B, N, C))


@pytest.mark.parametrize("sr_ratio", [1, 2])
@pytest.mark.parametrize("chunk_bytes", [1, 4096, 1 << 30])
def test_chunked_attention_equals_the_original(monkeypatch, sr_ratio, chunk_bytes):
    monkeypatch.setattr(T, "ATTN_CHUNK_BYTES", chunk_bytes)
    m = _attention(sr_ratio=sr_ratio)
    H, W = 6, 10
    x = torch.randn(2, H * W, 16)
    with torch.no_grad():
        want = _original(m, x, H, W)
        got = T._chunked_attention_forward(m, x, H, W)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_large_pages_are_shrunk_to_the_pixel_cap():
    from PIL import Image

    small = Image.new("RGB", (100, 200))
    assert T.shrink_to(small, 20_000) is small  # at the cap: untouched
    big = Image.new("RGB", (1000, 2000))
    out = T.shrink_to(big, 20_000)
    assert out.width * out.height <= 20_000
    assert out.width * out.height > 19_000
    assert abs(out.height / out.width - 2) < 0.05
    assert T.to_uint8(big, 20_000).shape == (out.height, out.width, 3)
    assert T.to_uint8(big, None).shape == (2000, 1000, 3)
