import torch
from typing import Optional, Union

from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLTextModel,
    Qwen3VLCausalLMOutputWithPast,
    apply_rotary_pos_emb,
    repeat_kv,
)


def find_visual_token_blocks(input_ids_1d: torch.Tensor, image_token_id: int):

    is_img = (input_ids_1d == image_token_id).int()
    diff = torch.diff(is_img,
                      prepend=torch.tensor([0], device=input_ids_1d.device),
                      append=torch.tensor([0], device=input_ids_1d.device))
    starts = (diff == 1).nonzero(as_tuple=True)[0]
    ends = (diff == -1).nonzero(as_tuple=True)[0]
    return [[s, e] for s, e in zip(starts.tolist(), ends.tolist())]


def SSP(
    attn_weights: torch.Tensor,
    keep_indices: torch.Tensor,
    current_retention_ratio: float,
    block_start: int,
    block_end: int,
    device: torch.device,
    bg_attn_ratio: float = 0.5,
    text_query_indices: torch.Tensor = None,
    **kwargs
 ) -> torch.Tensor:


    block_len = block_end - block_start
    keep_indices = keep_indices.view(-1)[:block_len]

    total_keep = max(1, int(block_len * current_retention_ratio))


    a = attn_weights.mean(dim=0)
    if text_query_indices is not None and text_query_indices.numel() > 0:
        attn_received = a.index_select(0, text_query_indices.to(a.device)).sum(dim=0)
    else:
        attn_received = a.sum(dim=0)
    block_attn = attn_received[block_start:block_end]

    fg_mask = (keep_indices == 1) | (keep_indices == 0)
    bg_mask = (keep_indices == -1)

    fg_indices = fg_mask.nonzero(as_tuple=True)[0]
    bg_indices = bg_mask.nonzero(as_tuple=True)[0]

    keep_mask = torch.zeros(block_len, dtype=torch.bool, device=device)


    num_fg_keep = min(max(1, int(fg_indices.numel() * current_retention_ratio)), total_keep) if fg_indices.numel() > 0 else 0
    if num_fg_keep > 0:
        fg_attn = block_attn[fg_indices]
        _, top_fg_idx = torch.topk(fg_attn, min(num_fg_keep, fg_indices.numel()))
        keep_mask[fg_indices[top_fg_idx]] = True

    remaining_quota = total_keep - keep_mask.sum().item()


    if remaining_quota > 0 and bg_indices.numel() > 0:

        m = bg_attn_ratio * current_retention_ratio
        num_bg_attn_keep = min(int(bg_indices.numel() * m), int(remaining_quota))
        if num_bg_attn_keep > 0:
            bg_attn = block_attn[bg_indices]
            _, top_bg_idx = torch.topk(bg_attn, min(num_bg_attn_keep, bg_indices.numel()))
            keep_mask[bg_indices[top_bg_idx]] = True
            remaining_quota -= num_bg_attn_keep


    if remaining_quota > 0:
        unselected = (~keep_mask).nonzero(as_tuple=True)[0]
        if unselected.numel() > 0:
            num_sample = min(int(remaining_quota), unselected.numel())
            sample_idx = torch.linspace(0, unselected.numel() - 1, steps=num_sample, device=device).long()
            keep_mask[unselected[sample_idx]] = True

    return keep_mask


class Qwen3VLTextModel_Ours(Qwen3VLTextModel):

    def set_prune(self, pruner_layer, input_ids, keep_indices, text_query_indices,
                  current_retention_ratio, bg_attn_ratio, image_token_id):
        self._prune_args = dict(
            pruner_layer=pruner_layer, input_ids=input_ids, keep_indices=keep_indices,
            text_query_indices=text_query_indices, current_retention_ratio=current_retention_ratio,
            bg_attn_ratio=bg_attn_ratio, image_token_id=image_token_id,
        )

    def _layer_attention(self, decoder_layer, hidden_states, position_embeddings, attention_mask):

        attn = decoder_layer.self_attn
        h = decoder_layer.input_layernorm(hidden_states)
        B, S = h.shape[:2]
        shape = (B, S, -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(h).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(h).view(shape)).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k = repeat_kv(k, attn.num_key_value_groups)
        scores = torch.matmul(q, k.transpose(2, 3)) * attn.scaling
        if attention_mask is not None:
            scores = scores + attention_mask[:, :, :, : k.shape[-2]]
        else:
            causal = torch.triu(
                torch.full((S, S), float("-inf"), device=scores.device, dtype=scores.dtype), diagonal=1)
            scores = scores + causal
        return torch.softmax(scores, dim=-1, dtype=torch.float32)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[list] = None,
        **kwargs,
    ) -> Union[tuple, BaseModelOutputWithPast]:

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(past_seen, past_seen + inputs_embeds.shape[1], device=inputs_embeds.device)

        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]

        causal_mask = create_causal_mask(
            config=self.config, input_embeds=inputs_embeds, attention_mask=attention_mask,
            cache_position=cache_position, past_key_values=past_key_values, position_ids=text_position_ids,
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        prune = getattr(self, "_prune_args", None)
        self._prune_args = None
        vpm = visual_pos_masks
        deepstack = list(deepstack_visual_embeds) if deepstack_visual_embeds is not None else None

        for layer_idx, decoder_layer in enumerate(self.layers):

            if (prune is not None and hidden_states.shape[1] > 1 and layer_idx == prune["pruner_layer"]):
                input_ids_1d = prune["input_ids"][0]
                visual_blocks = find_visual_token_blocks(input_ids_1d, prune["image_token_id"])
                if len(visual_blocks) > 0 and prune["keep_indices"] is not None:
                    current_block_start, current_block_end = visual_blocks[-1]
                    attn_weights = self._layer_attention(
                        decoder_layer, hidden_states, position_embeddings, causal_mask)
                    current_frame_keep_mask = SSP(
                        attn_weights=attn_weights[0],
                        keep_indices=prune["keep_indices"],
                        current_retention_ratio=prune["current_retention_ratio"],
                        block_start=current_block_start,
                        block_end=current_block_end,
                        device=hidden_states.device,
                        bg_attn_ratio=prune["bg_attn_ratio"],
                        text_query_indices=prune["text_query_indices"],
                    )
                    del attn_weights
                    final_retention_mask = torch.ones(hidden_states.shape[1], dtype=torch.bool, device=hidden_states.device)
                    final_retention_mask[current_block_start:current_block_end] = current_frame_keep_mask

                    print(f"[Attn Prune] Layer {layer_idx}")
                    print(f"[Attn Prune] Current frame: {current_block_start}-{current_block_end}, Keep: {current_frame_keep_mask.sum().item()}/{current_block_end - current_block_start}")

                    keep = final_retention_mask.nonzero(as_tuple=True)[0]
                    hidden_states = hidden_states[:, keep, :]
                    cache_position = torch.arange(hidden_states.shape[1], device=hidden_states.device)
                    text_position_ids = text_position_ids[:, keep]
                    cos, sin = position_embeddings
                    position_embeddings = (cos[:, keep, :], sin[:, keep, :])

                    if vpm is not None and deepstack is not None:
                        kept_visual = final_retention_mask[vpm[0]]
                        deepstack = [d[kept_visual] for d in deepstack]
                        vpm = vpm[:, keep]

                    causal_mask = create_causal_mask(
                        config=self.config, input_embeds=hidden_states, attention_mask=None,
                        cache_position=cache_position, past_key_values=None, position_ids=None,
                    )

            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

            if deepstack is not None and vpm is not None and layer_idx in range(len(deepstack)):
                hidden_states = self._deepstack_process(hidden_states, vpm, deepstack[layer_idx])

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)


class Qwen3VLForConditionalGeneration_ours(Qwen3VLForConditionalGeneration):

    def __init__(self, config):
        super().__init__(config)
        self.model.language_model = Qwen3VLTextModel_Ours._from_config(config.text_config)
        self.pruner_layer = 14
        self.current_retention_ratio = 0.75
        self.bg_attn_ratio = 0.5
        self.post_init()

    def _validate_model_kwargs(self, model_kwargs):
        pass

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        keep_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[tuple, Qwen3VLCausalLMOutputWithPast]:

        kwargs.pop("return_dict", None)
        kwargs.pop("output_attentions", None)
        kwargs.pop("output_hidden_states", None)
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        image_token_id = int(self.config.image_token_id)
        model = self.model
        lm = model.language_model

        if inputs_embeds is None and pixel_values is not None and input_ids is not None and input_ids.shape[1] > 1:
            if input_ids.shape[0] > 1:
                raise NotImplementedError("only support batch_size=1.")
            S0 = input_ids.shape[1]
            device = input_ids.device

            inputs_embeds = self.get_input_embeddings()(input_ids)
            image_embeds, deepstack_image_embeds = self.get_image_features(pixel_values, image_grid_thw)
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask = (input_ids == image_token_id)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask.unsqueeze(-1).expand_as(inputs_embeds), image_embeds)

            if position_ids is None:
                position_ids, _ = model.get_rope_index(input_ids, image_grid_thw, video_grid_thw, attention_mask=attention_mask)

            text_query_indices = (input_ids[0] != image_token_id).nonzero(as_tuple=True)[0]
            if self.pruner_layer is not None and self.pruner_layer >= 0:
                lm.set_prune(self.pruner_layer, input_ids, keep_indices, text_query_indices,
                             self.current_retention_ratio, self.bg_attn_ratio, image_token_id)

            lm_outputs = lm(
                input_ids=None,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                cache_position=torch.arange(S0, device=device),
                visual_pos_masks=image_mask,
                deepstack_visual_embeds=list(deepstack_image_embeds),
                **kwargs,
            )

            max_pos = int(position_ids.max().item())
            model.rope_deltas = torch.tensor([[max_pos + 1 - S0]], device=device)
            hidden_states = lm_outputs.last_hidden_state
            past_key_values = lm_outputs.past_key_values
            rope_deltas = model.rope_deltas
        else:
            outputs = model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                cache_position=cache_position,
                use_cache=use_cache,
                **kwargs,
            )
            hidden_states = outputs.last_hidden_state
            past_key_values = outputs.past_key_values
            rope_deltas = outputs.rope_deltas

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size)

        return Qwen3VLCausalLMOutputWithPast(
            loss=loss, logits=logits, past_key_values=past_key_values, rope_deltas=rope_deltas)

    def prepare_inputs_for_generation(self, input_ids, **kwargs):

        model_inputs = super().prepare_inputs_for_generation(input_ids, **kwargs)
        if "keep_indices" in kwargs:
            model_inputs["keep_indices"] = kwargs["keep_indices"]
        return model_inputs
