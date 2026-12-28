"""Unit tests for crash-proof AtomicCheckpointManager (SHA-256 verification, corruption fallback, RNG resume)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from wildfire_front.ml.atomic_checkpoint import AtomicCheckpointManager, ChunkTimer


def test_atomic_save_resume_and_corruption_fallback(tmp_path: Path) -> None:
    mgr = AtomicCheckpointManager(tmp_path / "run", higher_is_better=True)
    model = nn.Linear(4, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)

    # Save epoch 1
    x = torch.randn(3, 4)
    loss = model(x).pow(2).mean()
    loss.backward()
    opt.step()
    sched.step()
    r1 = mgr.save_epoch(epoch=1, metric=0.41, model=model, optimizer=opt, scheduler=sched, ema_state={"k": 1})
    assert r1["is_best"] is True
    w_ep1 = model.weight.detach().clone()

    # Save epoch 2 (better)
    opt.zero_grad()
    model(x).pow(2).mean().backward()
    opt.step()
    sched.step()
    r2 = mgr.save_epoch(epoch=2, metric=0.49, model=model, optimizer=opt, scheduler=sched, ema_state={"k": 2})
    assert r2["is_best"] is True
    w_ep2 = model.weight.detach().clone()

    # Clean resume restores epoch 2 exactly
    m2 = nn.Linear(4, 2)
    o2 = torch.optim.AdamW(m2.parameters(), lr=1e-2)
    s2 = torch.optim.lr_scheduler.StepLR(o2, step_size=1, gamma=0.5)
    res = mgr.load_for_resume(model=m2, optimizer=o2, scheduler=s2)
    assert res is not None and res["resumed_from"] == "latest.pt" and res["epoch"] == 2
    assert torch.allclose(m2.weight, w_ep2)
    assert res["ema_state"] == {"k": 2}

    # Corrupt latest.pt -> SHA-256 guard refuses it and safely falls back to prev.pt (epoch 1)
    mgr.latest_path.write_bytes(b"corrupted-bytes")
    m3 = nn.Linear(4, 2)
    res_fb = mgr.load_for_resume(model=m3)
    assert res_fb is not None and res_fb["resumed_from"] == "prev.pt" and res_fb["epoch"] == 1
    assert torch.allclose(m3.weight, w_ep1)


def test_chunk_timer_guard() -> None:
    timer = ChunkTimer(max_wall_sec=0.05)
    assert timer.should_stop(safety_margin_sec=0.0) is False
    assert timer.should_stop(safety_margin_sec=10.0) is True
