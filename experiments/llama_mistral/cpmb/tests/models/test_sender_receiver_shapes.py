from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_SRC = Path(__file__).resolve().parents[2] / "src"
if str(PROJECT_SRC) not in sys.path:
    sys.path.append(str(PROJECT_SRC))

from cpmb.data.sample_formats import QASample
from cpmb.modules.packet_builder import SenderPacketBuilder
from cpmb.modules.packet_reader import ReceiverPacketReader
from cpmb.modules.packet_types import CachedSenderState


class DummyTokenizer:
    def __init__(self) -> None:
        self.padding_side = "right"
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.pad_token_id = 0
        self.eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        tokens = [2 + (ord(char) % 47) for char in text]
        if add_special_tokens:
            tokens = tokens + [self.eos_token_id]
        return tokens or [self.eos_token_id]

    def __call__(
        self,
        texts,
        return_tensors: str | None = None,
        padding: bool = False,
        truncation: bool = False,
        add_special_tokens: bool = True,
    ):
        del truncation
        single = isinstance(texts, str)
        batch_texts = [texts] if single else list(texts)
        encoded = [self.encode(text, add_special_tokens=add_special_tokens) for text in batch_texts]
        if return_tensors != "pt":
            if single:
                return {"input_ids": encoded[0]}
            return {"input_ids": encoded}

        max_len = max(len(item) for item in encoded)
        padded_ids = []
        attention_masks = []
        for item in encoded:
            pad_len = max_len - len(item)
            if padding:
                if self.padding_side == "left":
                    padded = [self.pad_token_id] * pad_len + item
                    mask = [0] * pad_len + [1] * len(item)
                else:
                    padded = item + [self.pad_token_id] * pad_len
                    mask = [1] * len(item) + [0] * pad_len
            else:
                padded = item
                mask = [1] * len(item)
            padded_ids.append(padded)
            attention_masks.append(mask)
        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        }

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        tokens = []
        for token_id in token_ids:
            value = int(token_id)
            if skip_special_tokens and value in {self.pad_token_id, self.eos_token_id}:
                continue
            tokens.append(str(value))
        return " ".join(tokens)


class DummyBlock(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden_states)


class DummyReceiverModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 48,
        num_layers: int = 4,
        num_heads: int = 6,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
        )
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [DummyBlock(hidden_size) for _ in range(num_layers)]
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool = False,
        return_dict: bool = True,
    ):
        del attention_mask, use_cache, return_dict
        hidden_states = self.embed_tokens(input_ids)
        for block in self.model.layers:
            hidden_states = block(hidden_states)
        logits = self.lm_head(hidden_states)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.shape[-1]),
                labels.view(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(loss=loss, logits=logits)

    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 1,
        do_sample: bool = False,
        pad_token_id: int = 0,
        eos_token_id: int = 1,
        **_: object,
    ) -> torch.Tensor:
        del attention_mask, do_sample, pad_token_id
        append_tokens = torch.full(
            (input_ids.shape[0], max_new_tokens),
            fill_value=eos_token_id,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        return torch.cat([input_ids, append_tokens], dim=1)


def _build_cached_sender_state(
    layer_indices: list[int],
    token_count: int,
    sender_dim: int,
    *,
    cache_version: str,
    total_sender_layers: int,
) -> CachedSenderState:
    base_tokens = torch.arange(token_count * sender_dim, dtype=torch.float32).reshape(
        token_count,
        sender_dim,
    )
    layer_values = {
        layer_index: base_tokens + float(layer_index)
        for layer_index in layer_indices
    }
    layer_keys = {
        layer_index: (base_tokens * 0.5) + float(layer_index)
        for layer_index in layer_indices
    }
    question_key_summaries = {
        layer_index: layer_keys[layer_index][:8].mean(dim=0)
        for layer_index in layer_indices
    }
    return CachedSenderState(
        sample_id="sample-1",
        layer_values=layer_values,
        layer_keys=layer_keys,
        token_positions=torch.arange(100, 100 + token_count, dtype=torch.long),
        token_ids=torch.arange(1000, 1000 + token_count, dtype=torch.long),
        question_key_summaries=question_key_summaries,
        metadata={
            "cache_version": cache_version,
            "sender_layer_indices": list(layer_indices),
            "sender_total_num_layers": total_sender_layers,
            "sender_vcache_num_layers": total_sender_layers,
            "question_token_start": 1,
            "question_token_length": 4,
            "context_token_length": token_count,
        },
    )


def _build_sample() -> QASample:
    return QASample(
        sample_id="sample-1",
        question="Which tokens matter most?",
        context="Synthetic context for packet communication.",
        answer="The selected tokens.",
    )


def _build_final_v2_packet() -> tuple[QASample, object]:
    torch.manual_seed(0)
    sender_layers = [4, 8, 12, 16, 20, 24, 28]
    builder = SenderPacketBuilder(
        loaded_sender_model=None,
        sender_model_name_or_path="dummy-sender",
        receiver_hidden_size=48,
        sender_layer_indices=sender_layers,
        sender_layer_input_dims={layer_index: 32 for layer_index in sender_layers},
        sender_path="final_v2",
        packet_length=8,
        packet_proj_dim=16,
        t_sel=12,
        t_cand=20,
        candidate_pool_mode="auto_band",
        candidate_pool_start_ratio=0.35,
        candidate_pool_end_ratio=0.80,
        packet_pooling_mode="low_rank_v1",
        sender_projection_rank=8,
    )
    sample = _build_sample()
    cached_sender_state = _build_cached_sender_state(
        sender_layers,
        token_count=40,
        sender_dim=32,
        cache_version="v2",
        total_sender_layers=32,
    )
    packet, _ = builder.encode_cached_state(sample, cached_sender_state)
    return sample, packet


def test_sender_packet_builder_simplified_smoke() -> None:
    torch.manual_seed(0)
    sender_layers = [12, 16, 20, 24]
    sender_dim = 32
    receiver_hidden_size = 48
    builder = SenderPacketBuilder(
        loaded_sender_model=None,
        sender_model_name_or_path="dummy-sender",
        receiver_hidden_size=receiver_hidden_size,
        sender_layer_indices=sender_layers,
        sender_layer_input_dims={layer_index: sender_dim for layer_index in sender_layers},
        sender_path="simplified",
        packet_length=8,
        packet_proj_dim=16,
    )
    sample = _build_sample()
    cached_sender_state = _build_cached_sender_state(
        sender_layers,
        token_count=24,
        sender_dim=sender_dim,
        cache_version="v1",
        total_sender_layers=32,
    )

    packet, encoding = builder.encode_cached_state(sample, cached_sender_state)

    assert tuple(packet.packet.shape) == (8, receiver_hidden_size)
    assert packet.metadata["sender_path"] == "simplified"
    assert packet.metadata["packet_pooling_mode"] == "simple"
    assert packet.metadata["packet_space"] == "receiver_hidden"
    assert encoding.metadata["packet_shape"] == [1, 8, receiver_hidden_size]


def test_sender_packet_builder_final_v2_auto_band_low_rank_smoke() -> None:
    sample, packet = _build_final_v2_packet()
    del sample

    assert tuple(packet.packet.shape) == (8, 16)
    assert packet.metadata["sender_path"] == "final_v2"
    assert packet.metadata["candidate_pool_mode"] == "auto_band"
    assert packet.metadata["candidate_layer_indices"] == [12, 16, 20, 24]
    assert packet.metadata["auto_band_range"] == [11, 25]
    assert packet.metadata["packet_pooling_mode"] == "low_rank_v1"
    assert packet.metadata["packet_space"] == "latent"
    assert packet.metadata["packet_latent_dim"] == 16
    assert packet.metadata["selected_token_count"] == 12
    assert len(packet.metadata["selected_token_positions"]) == 12
    assert min(packet.metadata["selected_token_positions"]) >= 100
    assert packet.metadata["selection_metadata"]["coverage_preselected_count"] > 0
    assert packet.metadata["selection_metadata"]["dedup_kept_count"] == 12
    assert "v_score" in packet.metadata["selection_metadata"]
    assert "q_score" in packet.metadata["selection_metadata"]
    assert "redundancy_penalty" in packet.metadata["selection_metadata"]
    assert "final_score" in packet.metadata["selection_metadata"]
    assert packet.metadata["layer_reweight_metadata"]["layer_weights"]
    assert packet.metadata["fused_token_shape"] == [1, 12, 16]
    assert packet.metadata["packet_shape"] == [1, 8, 16]


def test_receiver_packet_reader_final_v2_sender_with_legacy_reader() -> None:
    sample, packet = _build_final_v2_packet()
    receiver_model = DummyReceiverModel()
    tokenizer = DummyTokenizer()
    reader = ReceiverPacketReader(
        receiver_model=receiver_model,
        inject_layer_indices=[1, 3],
        packet_input_dim=packet.packet_dim,
        reader_path="legacy",
        receiver_projection_rank=8,
        receiver_use_token_gate=True,
    )

    output = reader.forward_train_batch(
        tokenizer=tokenizer,
        device="cpu",
        questions=[sample.question],
        answers=[sample.answer],
        packet_batch=packet.packet.unsqueeze(0),
        max_input_length=256,
    )

    assert output.loss is not None
    assert output.logits.shape[0] == 1
    for layer_index in [1, 3]:
        layer_state = output.injection_state[layer_index]
        assert layer_state["called"] is True
        assert layer_state["reader_path"] == "legacy"
        assert layer_state["packet_input_shape"] == [1, 8, 16]
        assert layer_state["packet_projected_shape"] == [1, 8, 48]
        assert layer_state["delta_memory_shape"][0] == 1
        assert layer_state["updated_hidden_shape"][-1] == 48
        assert layer_state["gate_value"] is not None


def test_receiver_packet_reader_final_v2_sender_with_final_v2_reader() -> None:
    sample, packet = _build_final_v2_packet()
    receiver_model = DummyReceiverModel()
    tokenizer = DummyTokenizer()
    reader = ReceiverPacketReader(
        receiver_model=receiver_model,
        inject_layer_indices=[1, 3],
        packet_input_dim=packet.packet_dim,
        reader_path="final_v2",
        receiver_projection_rank=8,
        receiver_use_token_gate=True,
    )

    output = reader.forward_train_batch(
        tokenizer=tokenizer,
        device="cpu",
        questions=[sample.question],
        answers=[sample.answer],
        packet_batch=packet.packet.unsqueeze(0),
        max_input_length=256,
    )

    assert output.loss is not None
    assert output.logits.shape[0] == 1
    for layer_index in [1, 3]:
        layer_state = output.injection_state[layer_index]
        assert layer_state["called"] is True
        assert layer_state["reader_path"] == "final_v2"
        assert layer_state["packet_input_shape"] == [1, 8, 16]
        assert layer_state["projected_query_shape"][-1] == 48
        assert layer_state["projected_key_shape"] == [1, 8, 48]
        assert layer_state["projected_value_shape"] == [1, 8, 48]
        assert layer_state["gate_shape"][-1] == 1
        assert layer_state["delta_memory_shape"][-1] == 48
        assert layer_state["updated_hidden_shape"][-1] == 48
        assert layer_state["gate_value"] is not None
