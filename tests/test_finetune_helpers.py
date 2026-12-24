"""Unit tests for 03_finetune_maia3 helpers: bit unpacking, block freezing, loader, selection, and split combining."""

import importlib
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
import torch
from maia3.models import MAIA3Model

ft = importlib.import_module("pipeline.03_finetune_maia3")


def _tiny_model(num_blocks: int = 8) -> MAIA3Model:
    cfg = SimpleNamespace(
        history=8,
        use_padding=True,
        include_time_info=False,
        dim_emb=32,
        num_blocks=num_blocks,
        mlp_ratio=2.0,
        dropout=0.0,
        use_gab=True,
        use_relative_bias=False,
        use_absolute_pe=False,
        use_rms_norm=True,
        omit_qkv_biases=True,
        activation="gelu",
        dim_vit=64,
        head_hid_dim=64,
        num_heads=4,
        gab_gen_size=16,
        gab_per_square_dim=0,
        gab_intermediate_dim=16,
    )
    return MAIA3Model(cfg)


def test_unpack_batch_tensors_matches_numpy():
    rng = np.random.default_rng(7)
    bsz, bit_dim, token_dim, mask_dim = 4, 96, 97, 1858
    raw_tok = rng.integers(0, 2, size=(bsz, 64, bit_dim), dtype=np.uint8)
    raw_mask = rng.integers(0, 2, size=(bsz, mask_dim), dtype=np.uint8)
    packed_tok = np.stack([np.packbits(raw_tok[i].reshape(-1)) for i in range(bsz)], axis=0)
    packed_mask = np.stack([np.packbits(raw_mask[i]) for i in range(bsz)], axis=0)

    tok_t, mask_t = ft.unpack_batch_tensors(
        torch.from_numpy(packed_tok),
        torch.from_numpy(packed_mask),
        token_dim,
        bit_dim,
        mask_dim,
    )
    assert tok_t.shape == (bsz, 64, token_dim)
    assert mask_t.shape == (bsz, mask_dim)
    assert np.array_equal(tok_t[:, :, :bit_dim].numpy().astype(np.uint8), raw_tok)
    assert np.all(tok_t[:, :, bit_dim:].numpy() == 0.0)
    assert np.array_equal(mask_t.numpy().astype(np.uint8), raw_mask)


def test_configure_trainable_params_ladder():
    m = _tiny_model(num_blocks=8)
    _, head_p = ft.configure_trainable_params(m, "head", 3e-4, None, num_blocks=8)
    head_names = {n for n, p in m.named_parameters() if p.requires_grad}
    assert head_names == {"proj_sq_from.weight", "proj_sq_to.weight", "promo_bias_proj.weight"}
    assert len(head_p) == 3

    ft.configure_trainable_params(m, "last2", 1e-4, 1.5e-5, num_blocks=8)
    l2_names = {n for n, p in m.named_parameters() if p.requires_grad}
    assert any(n.startswith("transformer.layers.6.") for n in l2_names)
    assert any(n.startswith("transformer.layers.7.") for n in l2_names)
    assert not any(n.startswith("transformer.layers.5.") for n in l2_names)
    assert "transformer.norm.weight" in l2_names
    assert not any(n.startswith(ft.AUX_HEAD_PREFIXES) for n in l2_names)

    ft.configure_trainable_params(m, "last4", 1e-4, 1.5e-5, num_blocks=8)
    l4_names = {n for n, p in m.named_parameters() if p.requires_grad}
    assert any(n.startswith("transformer.layers.4.") for n in l4_names)
    assert not any(n.startswith("transformer.layers.3.") for n in l4_names)
    assert "transformer.norm.weight" in l4_names
    assert not any(n.startswith(ft.AUX_HEAD_PREFIXES) for n in l4_names)

    ft.configure_trainable_params(m, "full", 1e-4, 1.5e-5, num_blocks=8)
    full_names = {n for n, p in m.named_parameters() if p.requires_grad}
    assert "token_projection.weight" in full_names
    assert "gab_shared_weight" in full_names
    assert not any(n.startswith(ft.AUX_HEAD_PREFIXES) for n in full_names)


def test_collate_is_picklable_for_windows_spawn():
    collate = ft.make_collate_fn(97, 96, 1858, packed=True)
    restored = pickle.loads(pickle.dumps(collate))
    assert restored.packed is True
    assert restored.token_dim == 97


def test_packed_batch_loader_and_save_load(tmp_path: Path):
    rng = np.random.default_rng(123)
    n = 11
    ds = ft.PackedMaia3Dataset(
        tok_bits=rng.integers(0, 256, size=(n, 768), dtype=np.uint8),
        mask_bits=rng.integers(0, 256, size=(n, 233), dtype=np.uint8),
        mv_idxs=np.arange(n, dtype=np.int32),
        self_elos=np.full(n, 1500, dtype=np.int32),
        oppo_elos=np.full(n, 1520, dtype=np.int32),
        weights=np.linspace(0.25, 1.0, n, dtype=np.float32),
        token_dim=97,
        bit_dim=96,
        mask_dim=1858,
        plies=np.arange(n, dtype=np.int16) * 2,
    )
    cache = tmp_path / "ds.npz"
    ds.save(cache)
    loaded = ft.PackedMaia3Dataset.load(cache)
    assert loaded.plies is not None
    assert np.array_equal(loaded.plies, ds.plies)
    # File handle must be closed on Windows so overwrite/unlink succeeds immediately
    cache.unlink()

    seq_loader = ft.PackedBatchLoader(loaded, batch_size=4, shuffle=False)
    assert len(seq_loader) == 3
    mvs_seq = torch.cat([b[2] for b in seq_loader]).tolist()
    assert mvs_seq == list(range(n))

    shuf_loader = ft.PackedBatchLoader(loaded, batch_size=4, shuffle=True, seed=42)
    shuf_loader.set_epoch(1)
    ep1 = torch.cat([b[2] for b in shuf_loader]).tolist()
    shuf_loader.set_epoch(2)
    ep2 = torch.cat([b[2] for b in shuf_loader]).tolist()
    shuf_loader.set_epoch(1)
    ep1_repeat = torch.cat([b[2] for b in shuf_loader]).tolist()
    assert sorted(ep1) == list(range(n))
    assert ep1 == ep1_repeat
    assert ep1 != ep2


def test_is_better_val_round8_rule():
    prev = {"nll": 1.1000, "m11_nll": 1.2000}
    # Lower m11_nll wins even when overall nll is slightly higher
    assert ft.is_better_val({"nll": 1.1050, "m11_nll": 1.1950}, prev, select_metric="m11_nll") is True
    # Worse m11_nll loses even when overall nll improves
    assert ft.is_better_val({"nll": 1.0500, "m11_nll": 1.2010}, prev, select_metric="m11_nll") is False
    # Tie on m11_nll breaks on overall nll
    assert ft.is_better_val({"nll": 1.0900, "m11_nll": 1.2000}, prev, select_metric="m11_nll") is True
    # Explicit nll mode ignores m11_nll
    assert ft.is_better_val({"nll": 1.0500, "m11_nll": 1.2010}, prev, select_metric="nll") is True


def test_combine_splits_filters_test_white_move2_and_reweights(tmp_path: Path):
    def _dummy_ds(n: int) -> ft.PackedMaia3Dataset:
        return ft.PackedMaia3Dataset(
            tok_bits=np.zeros((n, 768), dtype=np.uint8),
            mask_bits=np.zeros((n, 233), dtype=np.uint8),
            mv_idxs=np.arange(n, dtype=np.int32),
            self_elos=np.full(n, 1500, dtype=np.int32),
            oppo_elos=np.full(n, 1500, dtype=np.int32),
            weights=np.ones(n, dtype=np.float32),
            token_dim=97,
            bit_dim=96,
            mask_dim=1858,
            plies=np.zeros(n, dtype=np.int16),
        )

    b_nc3 = chess.Board()
    b_nc3.push_san("e4")
    b_nc3.push_san("e5")
    b_d4 = chess.Board()
    b_d4.push_san("e4")
    b_d4.push_san("e5")

    train_rows = [{"game_idx": 0, "date": "2024-01-01T00:00:00Z", "ply": 0, "color": "white", "fen": chess.STARTING_FEN, "move_uci": "e2e4"}]
    val_rows = [{"game_idx": 1, "date": "2025-01-01T00:00:00Z", "ply": 0, "color": "white", "fen": chess.STARTING_FEN, "move_uci": "e2e4"}]
    test_rows = [
        # Game 2: White 2.Nc3 -> keep moves 1-10 and 11+
        {"game_idx": 2, "date": "2026-01-01T00:00:00Z", "ply": 2, "color": "white", "fen": b_nc3.fen(), "move_uci": "b1c3"},
        # Game 3: White 2.d4 -> drop ply 2, keep ply 20
        {"game_idx": 3, "date": "2026-01-01T00:00:00Z", "ply": 2, "color": "white", "fen": b_d4.fen(), "move_uci": "d2d4"},
        {"game_idx": 3, "date": "2026-01-01T00:00:00Z", "ply": 20, "color": "white", "fen": chess.STARTING_FEN, "move_uci": "a2a3"},
        # Game 4: Black -> keep
        {"game_idx": 4, "date": "2026-01-01T00:00:00Z", "ply": 1, "color": "black", "fen": chess.STARTING_FEN, "move_uci": "g7g6"},
    ]
    tr_p, va_p, te_p = tmp_path / "tr.jsonl", tmp_path / "va.jsonl", tmp_path / "te.jsonl"
    for p, rows in [(tr_p, train_rows), (va_p, val_rows), (te_p, test_rows)]:
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    combined = ft.combine_splits_dataset(
        _dummy_ds(1),
        _dummy_ds(1),
        _dummy_ds(4),
        train_jsonl=tr_p,
        val_jsonl=va_p,
        test_jsonl=te_p,
        white_move2="Nc3",
        half_life_days=365.0,
    )
    # 1 train + 1 val + 3 kept test (game 3 ply 2 dropped)
    assert len(combined) == 5
    # Unified recency weights: 2024 (~0.25) < 2025 (~0.5) < 2026 (1.0)
    assert combined.weights[0] < combined.weights[1] < combined.weights[2]
    assert np.isclose(combined.weights[-1], 1.0)


def test_lora_injection_and_exact_merge_equivalence():
    torch.manual_seed(7)
    base = _tiny_model(num_blocks=4).eval()
    orig_sd = {k: v.clone() for k, v in base.state_dict().items()}

    tokens = torch.randn(3, 64, 97)
    se = torch.tensor([1600, 1700, 1800], dtype=torch.long)
    oe = torch.tensor([1600, 1700, 1800], dtype=torch.long)
    with torch.no_grad():
        lm_base, lv_base = ft.forward_maia3_fast(base, tokens, se, oe, need_value=True)

    # Inject LoRA rank=4 (alpha=8): initially B=0 so output matches base bit-for-bit
    ft.inject_lora_adapters(base, rank=4, alpha=8.0)
    _, trainable = ft.configure_trainable_params(base, "lora", head_lr=1e-4, backbone_lr=2e-4, num_blocks=4)
    trainable_names = {n for n, p in base.named_parameters() if p.requires_grad}
    assert any("lora_A" in n for n in trainable_names)
    assert any("lora_B" in n for n in trainable_names)
    assert "proj_sq_from.weight" in trainable_names
    assert not any(n.endswith("base.weight") or n.endswith("in_proj_weight") for n in trainable_names)
    assert len(trainable) > 3

    with torch.no_grad():
        lm_init, lv_init = ft.forward_maia3_fast(base, tokens, se, oe, need_value=True)
    assert float((lm_init - lm_base).abs().max()) < 1e-5
    assert float((lv_init - lv_base).abs().max()) < 1e-5

    # Perturb LoRA B weights so adapter deltas are non-zero, then verify merged state_dict matches identically
    with torch.no_grad():
        for name, p in base.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.05)
        lm_lora, lv_lora = ft.forward_maia3_fast(base, tokens, se, oe, need_value=True)
    assert float((lm_lora - lm_base).abs().max()) > 1e-3

    merged_sd = ft.extract_merged_state_dict(base)
    assert set(merged_sd.keys()) == set(orig_sd.keys())
    reloaded = _tiny_model(num_blocks=4).eval()
    reloaded.load_state_dict(merged_sd, strict=True)
    with torch.no_grad():
        lm_merged, lv_merged = ft.forward_maia3_fast(reloaded, tokens, se, oe, need_value=True)
    assert float((lm_merged - lm_lora).abs().max()) < 1e-5
    assert float((lv_merged - lv_lora).abs().max()) < 1e-5


def test_forward_maia3_fast_matches_upstream_exact():
    torch.manual_seed(0)
    m = _tiny_model(num_blocks=4).eval()
    tokens = torch.randn(3, 64, 97)
    se = torch.tensor([1400, 1700, 2100], dtype=torch.long)
    oe = torch.tensor([1450, 1650, 2000], dtype=torch.long)
    with torch.no_grad():
        ref_lm, ref_lv, _ = m(tokens, se, oe)
        fast_lm, fast_lv = ft.forward_maia3_fast(m, tokens, se, oe, need_value=True)
        fast_lm_only, none_lv = ft.forward_maia3_fast(m, tokens, se, oe, need_value=False)
    assert none_lv is None
    assert fast_lv is not None
    assert torch.allclose(fast_lm, ref_lm, atol=1e-6, rtol=0.0)
    assert torch.allclose(fast_lm_only, ref_lm, atol=1e-6, rtol=0.0)
    assert torch.allclose(fast_lv, ref_lv, atol=1e-6, rtol=0.0)


def test_masked_policy_and_wdl_kl_properties():
    logits_ref = torch.tensor([[1.0, 2.0, -5.0, 0.5], [0.0, 0.0, 3.0, 1.0]])
    legal = torch.tensor([[True, True, False, True], [True, False, True, True]])
    # Identical logits -> KL == 0
    kl_zero = ft.compute_masked_kl(logits_ref, logits_ref, legal)
    assert float(kl_zero.abs().max()) < 1e-6

    # Changing an ILLEGAL move logit must not affect masked KL
    logits_illegal_changed = logits_ref.clone()
    logits_illegal_changed[0, 2] = 999.0
    logits_illegal_changed[1, 1] = -999.0
    kl_illegal = ft.compute_masked_kl(logits_illegal_changed, logits_ref, legal)
    assert float(kl_illegal.abs().max()) < 1e-6

    # Perturbing a legal move logit produces strictly positive KL with non-zero gradient
    logits_mod = logits_ref.clone().requires_grad_(True)
    shifted = logits_mod + torch.tensor([[0.5, -0.5, 0.0, 0.0], [0.0, 0.0, -0.8, 0.8]])
    kl_pos = ft.compute_masked_kl(shifted, logits_ref, legal)
    assert torch.all(kl_pos > 1e-3)
    kl_pos.sum().backward()
    assert logits_mod.grad is not None and float(logits_mod.grad.abs().sum()) > 0.0

    # WDL KL zero on identical, positive on shifted
    v_ref = torch.tensor([[0.2, 0.1, 0.7], [1.0, -0.5, -0.5]])
    assert float(ft.compute_wdl_kl(v_ref, v_ref).abs().max()) < 1e-6
    assert torch.all(ft.compute_wdl_kl(v_ref + torch.tensor([[0.4, 0.0, -0.4], [0.0, 0.5, -0.5]]), v_ref) > 1e-3)


def test_sparse_teacher_kl_matches_dense_kl_exact():
    logits_teacher = torch.tensor([[1.2, 2.4, -5.0, 0.3, -1.1], [0.0, 0.0, 3.1, 1.4, 0.2]])
    logits_student = torch.tensor([[0.8, 1.9, 9.0, 0.7, -0.4], [0.5, -8.0, 2.2, 1.9, -0.3]], requires_grad=True)
    legal = torch.tensor([[True, True, False, True, True], [True, False, True, True, True]])

    dense_kl = ft.compute_masked_kl(logits_student, logits_teacher, legal)

    # Extract exact top-4 legal moves (all legal moves here) from teacher
    probs_t = torch.softmax(logits_teacher.masked_fill(~legal, -1e9), dim=-1).masked_fill(~legal, 0.0)
    top_p, top_i = probs_t.topk(4, dim=-1)
    sparse_kl = ft.compute_sparse_teacher_kl(logits_student, legal, top_i, top_p)
    assert torch.allclose(sparse_kl, dense_kl, atol=1e-6, rtol=0.0)
    sparse_kl.sum().backward()
    assert logits_student.grad is not None and float(logits_student.grad.abs().sum()) > 0.0

    # WDL KL from probs matches WDL KL from logits
    v_t = torch.tensor([[0.2, 0.1, 0.7], [1.0, -0.5, -0.5]])
    v_s = torch.tensor([[0.5, -0.2, 0.3], [0.4, 0.1, -0.4]])
    assert torch.allclose(
        ft.compute_wdl_kl_from_probs(v_s, torch.softmax(v_t, dim=-1)),
        ft.compute_wdl_kl(v_s, v_t),
        atol=1e-6,
        rtol=0.0,
    )


def test_count_trained_games(tmp_path: Path):
    def write(name: str, rows: list[dict]) -> Path:
        p = tmp_path / name
        p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return p

    train = write("train.jsonl", [{"game_idx": g} for g in (0, 0, 1, 2)])
    val = write("val.jsonl", [{"game_idx": 3}])
    # Game 4 has only an off-repertoire 2.d4 row, so the Nc3 filter removes it entirely.
    fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
    test = write(
        "test.jsonl",
        [
            {"game_idx": 4, "color": "white", "ply": 2, "fen": fen, "move_uci": "d2d4"},
            {"game_idx": 5, "color": "white", "ply": 2, "fen": fen, "move_uci": "b1c3"},
        ],
    )

    assert ft.count_trained_games(train) == 3
    assert ft.count_trained_games(train, max_train_games=2) == 2
    assert ft.count_trained_games(train, max_train_games=10) == 3
    assert ft.count_trained_games(train, val_jsonl=val, test_jsonl=test) == 6
    assert ft.count_trained_games(train, val_jsonl=val, test_jsonl=test, white_move2="Nc3") == 5
    assert ft.count_trained_games(train, val_jsonl=tmp_path / "missing.jsonl") is None
