import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from typing import Optional, Tuple, Union, List, Dict, Any

from transformers.utils import add_start_docstrings_to_model_forward, replace_return_docstrings,TransformersKwargs,is_torchdynamo_compiling
from transformers import AutoConfig, AutoModel
from transformers.cache_utils import Cache, DynamicCache
from transformers.processing_utils import Unpack

from transformers.utils import TransformersKwargs, is_torchdynamo_compiling, logging
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs

from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLModelOutputWithPast,
    Qwen2_5_VLCausalLMOutputWithPast,
    Qwen2_5_VLModel,
    Qwen2_5_VLTextModel,
    create_causal_mask,

)






class Qwen2_5_VLTextModel_Ours(Qwen2_5_VLTextModel):

    def __init__(self, config):
        super().__init__(config)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        pruner_layer: Optional[int] = None,
        keep_indices: Optional[torch.Tensor] = None,
        current_block_start: Optional[int] = None,
        current_block_end: Optional[int] = None,
        current_retention_ratio: Optional[float] = None,
        bg_attn_ratio: Optional[float] = None,
        text_query_indices: Optional[torch.Tensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
     ) -> Union[tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        # torch.jit.trace() doesn't support cache objects in the output
        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache()

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        # the hard coded `3` is for temporal, height and width.
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        # NOTE: we need to pass text position ids for packing. Qwen2-VL uses 3D positions
        # where each dim indicates visual spatial positions for temporal/height/width grids.
        # There are two scenarios when FA2-like packed masking might be activated.
        # 1. User specifically passed packed `position_ids` and no attention mask.
        #    In this case we expect the useer to create correct position ids for all 3 grids
        #    and prepend text-only position ids to it. The final tensor will be [4, bs, seq-len]
        # 2. User runs forward with no attention mask and no position ids. In this case, position ids
        #    are prepared by the model (`get_rope_index`) as `[4, bs, seq-len]` tensor. Text-only positions are
        #    prepended by us when creating positions so that the mask is constructed correctly. NOTE: failing to pass
        #    text-only positions will cause incorrect mask construction, do not change `prepare_input_for_generation`
        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]

        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            # Prepare mask arguments
            mask_kwargs = {
                "config": self.config,
                "input_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "position_ids": text_position_ids,
            }
            # Create the masks
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            # The sliding window alternating layers are not always activated depending on the config
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        
        need_attn_prune = (
                          pruner_layer is not None and pruner_layer >= 0 and
                          keep_indices is not None and
                          current_block_start is not None and
                          current_block_end is not None)
        
        for layer_idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            
            is_prune_layer = (layer_idx == pruner_layer and hidden_states.shape[1] > 1)
            

            layer_output_attentions = output_attentions
            if is_prune_layer and need_attn_prune:
                layer_output_attentions = True

            layer_output_attentions = output_attentions or is_prune_layer
            

            original_attn_impl = None
            if is_prune_layer and self.config._attn_implementation != "eager":
                original_attn_impl = self.config._attn_implementation
                self.config._attn_implementation = "eager"

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                position_ids=text_position_ids,
                past_key_value=past_key_values,
                output_attentions=layer_output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

            hidden_states = layer_outputs[0]
            
            if original_attn_impl is not None:
                self.config._attn_implementation = original_attn_impl
            
            if is_prune_layer and need_attn_prune:
                
                attn_weights = layer_outputs[1]  
                if attn_weights is not None:
                    
                    attn_weights_0 = attn_weights[0]  
                    
                    

                    
                    
                    current_frame_keep_mask = SSP(
                        attn_weights=attn_weights_0,
                        keep_indices=keep_indices,
                        current_retention_ratio=current_retention_ratio,
                        block_start=current_block_start,
                        block_end=current_block_end,
                        device=hidden_states.device,
                        bg_attn_ratio=bg_attn_ratio,
                        text_query_indices=text_query_indices,
                    )

                    final_retention_mask = torch.ones(hidden_states.shape[1], dtype=torch.bool, device=hidden_states.device)
                    final_retention_mask[current_block_start:current_block_end] = current_frame_keep_mask

                    print(f"[Attn Prune] Layer {pruner_layer}")
                    print(f"[Attn Prune] Current frame: {current_block_start}-{current_block_end}, Keep: {current_frame_keep_mask.sum().item()}/{current_block_end - current_block_start}")

                    hidden_states = hidden_states[:, final_retention_mask, :]
                    new_seq_len = hidden_states.shape[1]
                    cache_position = cache_position[final_retention_mask]
                    position_ids = position_ids[:, :, final_retention_mask]
                    text_position_ids = text_position_ids[:, final_retention_mask]
                    attention_mask = attention_mask[:, final_retention_mask]

                    if position_embeddings is not None:
                        if isinstance(position_embeddings, tuple):
                            cos, sin = position_embeddings
                            cos = cos[:, :, final_retention_mask, :]
                            sin = sin[:, :, final_retention_mask, :]
                            position_embeddings = (cos, sin)

                    mask_kwargs = {
                        "config": self.config,
                        "input_embeds": hidden_states,
                        "attention_mask": attention_mask,
                        "cache_position": cache_position,
                        "past_key_values": None,
                        "position_ids": text_position_ids,
                    }
                    causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
                    if self.has_sliding_layers:
                        causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)


        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if not return_dict:
            return tuple(
                v for v in [hidden_states, past_key_values, all_hidden_states, all_self_attns] if v is not None
            )
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class Qwen2_5_VLModel_ours(Qwen2_5_VLModel):

    
    def __init__(self, config):
        super().__init__(config)
        self.language_model = Qwen2_5_VLTextModel_Ours._from_config(config.text_config)
        self.post_init()
    
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
        pruner_layer: Optional[int] = None,
        keep_indices: Optional[torch.Tensor] = None,
        current_block_start: Optional[int] = None,
        current_block_end: Optional[int] = None,
        current_retention_ratio: Optional[float] = None,
        bg_attn_ratio: Optional[float] = None,
        **kwargs: Unpack[TransformersKwargs],
     ) -> Union[tuple, Qwen2_5_VLModelOutputWithPast]:
        r"""
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
            The rope index difference between sequence length and multimodal rope.
        second_per_grid_ts (`torch.Tensor` of shape `(num_videos)`, *optional*):
            The time interval (in seconds) for each grid along the temporal dimension in the 3D position IDs.
        """

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        if pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values, image_grid_thw)
            image_embeds = torch.cat(image_embeds, dim=0)

            if input_ids is None:
                image_mask = inputs_embeds == self.get_input_embeddings()(
                    torch.tensor(self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
                image_mask = image_mask.all(-1)
            else:
                image_mask = input_ids == self.config.image_token_id

            n_image_tokens = (image_mask).sum()
            image_mask = image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            n_image_features = image_embeds.shape[0]
            if not is_torchdynamo_compiling() and n_image_tokens != n_image_features:
                print(f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}")
                # raise ValueError(
                #     f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                # )
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            video_embeds = torch.cat(video_embeds, dim=0)

            if input_ids is None:
                video_mask = inputs_embeds == self.get_input_embeddings()(
                    torch.tensor(self.config.video_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
                video_mask = video_mask.all(-1)
            else:
                video_mask = input_ids == self.config.video_token_id

            n_video_tokens = (video_mask).sum()
            n_video_features = video_embeds.shape[0]
            video_mask = video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            if not is_torchdynamo_compiling() and n_video_tokens != n_video_features:
                raise ValueError(
                    f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"
                )

            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        if position_ids is None:
            # Calculate RoPE index once per generation in the pre-fill stage only.
            # When compiling, we can't check tensor values thus we check only input length
            # It is safe to assume that `length!=1` means we're in pre-fill because compiled
            # models currently cannot do asssisted decoding
            prefill_compiled_stage = is_torchdynamo_compiling() and (
                (input_ids is not None and input_ids.shape[1] != 1)
                or (inputs_embeds is not None and inputs_embeds.shape[1] != 1)
            )
            prefill_noncompiled_stage = not is_torchdynamo_compiling() and (
                (cache_position is not None and cache_position[0] == 0)
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            )
            if (prefill_compiled_stage or prefill_noncompiled_stage) or self.rope_deltas is None:
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    second_per_grid_ts=second_per_grid_ts,
                    attention_mask=attention_mask,
                )
                self.rope_deltas = rope_deltas
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, 1, -1).expand(3, batch_size, -1)
                if cache_position is not None:
                    delta = (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                else:
                    delta = torch.zeros((batch_size, seq_length), device=inputs_embeds.device)
                delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=1)
                position_ids += delta.to(position_ids.device)

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
            pruner_layer=pruner_layer,
            keep_indices=keep_indices,
            current_block_start=current_block_start,
            current_block_end=current_block_end,
            current_retention_ratio=current_retention_ratio,
            bg_attn_ratio=bg_attn_ratio,
            **kwargs,
        )

        output = Qwen2_5_VLModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )
        return output if return_dict else output.to_tuple()




def find_visual_token_blocks(input_ids_1d: torch.Tensor, 
                             image_token_id: int) -> List[List[int]]:


    is_img = (input_ids_1d == image_token_id)

    is_img_int = is_img.int()
    

    diff = torch.diff(is_img_int, prepend=torch.tensor([0], device=input_ids_1d.device), append=torch.tensor([0], device=input_ids_1d.device))
    
    starts = (diff == 1).nonzero(as_tuple=True)[0]
    ends = (diff == -1).nonzero(as_tuple=True)[0] 
    

    blocks = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        blocks.append([s, e])
        
    return blocks
  

def infer_image_size(block_len, image_grid_thw):

    H = None
    W = None
    if image_grid_thw is not None:
        if isinstance(image_grid_thw, torch.Tensor):
            if image_grid_thw.numel() >= 3 and image_grid_thw.shape[-1] == 3:
                arr = image_grid_thw.view(-1, 3)[-1]
                t, h, w = int(arr[0].item()), int(arr[1].item()), int(arr[2].item())
                if t * h * w == block_len or h * w == block_len:
                    H, W = h, w
            elif image_grid_thw.numel() == 3:
                vec = image_grid_thw.view(-1)
                t, h, w = int(vec[0].item()), int(vec[1].item()), int(vec[2].item())
                if t * h * w == block_len or h * w == block_len:
                    H, W = h, w
        elif isinstance(image_grid_thw, (list, tuple)):
            flat = list(image_grid_thw)
            try:
                if len(flat) >= 3 and isinstance(flat[-1], (list, tuple, torch.Tensor)):
                    last = flat[-1]
                    if isinstance(last, torch.Tensor):
                        last = last.view(-1).tolist()
                    t, h, w = int(last[0]), int(last[1]), int(last[2])
                    if t * h * w == block_len or h * w == block_len:
                        H, W = h, w
                elif len(flat) == 3:
                    t, h, w = int(flat[0]), int(flat[1]), int(flat[2])
                    if t * h * w == block_len or h * w == block_len:
                        H, W = h, w
            except Exception:
                pass
    if H is None or W is None:
        h_guess = int(math.sqrt(block_len))
        while h_guess > 1 and block_len % h_guess != 0:
            h_guess -= 1
        H = h_guess
        W = block_len // H
    return H, W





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


class Qwen2_5_VLForConditionalGeneration_ours(Qwen2_5_VLForConditionalGeneration):
    def __init__(self, config):
            super().__init__(config)
            self.model = Qwen2_5_VLModel_ours(config)
            self.pruner_layer = 2
    
            self.current_retention_ratio = 0.75  
            self.bg_attn_ratio = 0.3 



    def _validate_model_kwargs(self, model_kwargs: Dict[str, Any]):

        pass

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        keep_indices: Optional[torch.Tensor] = None,
        **kwargs: Unpack[TransformersKwargs],
     ) -> Union[tuple, Qwen2_5_VLCausalLMOutputWithPast]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
            The rope index difference between sequence length and multimodal rope.
        second_per_grid_ts (`torch.Tensor` of shape `(num_videos)`, *optional*):
            The time interval (in seconds) for each grid along the temporal dimension in the 3D position IDs.

        Example:

        ```python
        >>> from PIL import Image
        >>> import requests
        >>> from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        >>> model = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
        >>> processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

        >>> messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "What is shown in this image?"},
                ],
            },
        ]
        >>> url = "https://www.ilankelman.org/stopsigns/australia.jpg"
        >>> image = Image.open(requests.get(url, stream=True).raw)

        >>> text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        >>> inputs = processor(text=[text], images=[image], vision_infos=[vision_infos])

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "The image shows a street scene with a red stop sign in the foreground. In the background, there is a large red gate with Chinese characters ..."
        ```"""



        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        
        if "return_dict" in kwargs:
            del kwargs["return_dict"]


        select_pixel = False
        if pixel_values is not None:
            select_pixel = True

        if select_pixel:
            if input_ids.shape[0] > 1:
                raise NotImplementedError("only support batch_size=1.")
            
        current_block_start = None
        current_block_end = None
        if  select_pixel:
            visual_blocks = find_visual_token_blocks(input_ids[0], self.config.image_token_id)
            if len(visual_blocks) > 0:
                current_block_start, current_block_end = visual_blocks[-1]

       
        text_query_indices = None
        if select_pixel and input_ids is not None:
            text_query_indices = (input_ids[0] != self.config.image_token_id).nonzero(as_tuple=True)[0]

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
            pruner_layer=self.pruner_layer,
            keep_indices=keep_indices,
            current_block_start=current_block_start,
            current_block_end=current_block_end,
            text_query_indices=text_query_indices,
            current_retention_ratio=self.current_retention_ratio,
            bg_attn_ratio=self.bg_attn_ratio,
            **kwargs,
        )

        hidden_states = outputs[0]

        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size)

        return Qwen2_5_VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=outputs.rope_deltas,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        **kwargs,
     ):

        model_inputs = super().prepare_inputs_for_generation(
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=use_cache,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            **kwargs,
        )
        
        if "keep_indices" in kwargs:
            model_inputs["keep_indices"] = kwargs["keep_indices"] 
        return model_inputs

