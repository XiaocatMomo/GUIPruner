import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from typing import Optional, Tuple, Union, List, Dict, Any

from transformers.utils import add_start_docstrings_to_model_forward, replace_return_docstrings
from transformers.cache_utils import Cache, StaticCache, DynamicCache

from transformers.models.qwen2_vl.modeling_qwen2_vl import (
    Qwen2VLForConditionalGeneration,
    Qwen2VLCausalLMOutputWithPast,
    QWEN2_VL_INPUTS_DOCSTRING,
    _CONFIG_FOR_DOC,
    Qwen2VLModel,
    BaseModelOutputWithPast,
    AttentionMaskConverter,
    Qwen2VLAttention,
    Qwen2VLFlashAttention2,
)



class Qwen2VLModel_Ours(Qwen2VLModel):
    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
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
        bg_attn_ratio: float = 0.5,
        text_query_indices: Optional[torch.Tensor] = None,

    ) -> Union[Tuple, BaseModelOutputWithPast]:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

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
        elif position_ids.dim() == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        causal_mask = self._update_causal_mask(
            attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
        )

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None
        

        need_attn_prune = (pruner_layer is not None and pruner_layer >= 0 and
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


            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    layer_output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            else:
                use_eager = layer_output_attentions and isinstance(decoder_layer.self_attn, Qwen2VLFlashAttention2)
                if use_eager:
                    decoder_layer.self_attn.__class__ = Qwen2VLAttention
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=layer_output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )
                if use_eager:
                    decoder_layer.self_attn.__class__ = Qwen2VLFlashAttention2

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache = layer_outputs[2 if layer_output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)


            if is_prune_layer:
                if need_attn_prune:

                    
                    attn_weights = layer_outputs[1]  # (batch, num_heads, seq_len, seq_len)
                    if attn_weights is not None:

                        
                        attn_weights_0 = attn_weights[0]  # (num_heads, seq_len, seq_len)
                        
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
                    else:
                        print(f"[Warning] attn_weights is None at layer {pruner_layer}")
                
                if final_retention_mask is not None:
                    print(f"pruner_layer is {pruner_layer}")
                    print(f"final_retention_mask.shape is {final_retention_mask.shape}")
                    print(f"Tokens before prune: {hidden_states.shape[1]}, after: {final_retention_mask.sum().item()}")

                    hidden_states = hidden_states[:, final_retention_mask, :]
                    cache_position = cache_position[final_retention_mask]
                    causal_mask = self._update_causal_mask(
                        None, hidden_states, cache_position, None, output_attentions
                    )
                    position_ids = position_ids[:, :, final_retention_mask]
                    if position_embeddings is not None:
                        if isinstance(position_embeddings, tuple):
                            cos, sin = position_embeddings
                            cos = cos[:, :, final_retention_mask, :]
                            sin = sin[:, :, final_retention_mask, :]
                            position_embeddings = (cos, sin)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None

        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

    # Copied from transformers.models.llama.modeling_llama.LlamaModel._update_causal_mask
    def _update_causal_mask(
        self,
        attention_mask: torch.Tensor,
        input_tensor: torch.Tensor,
        cache_position: torch.Tensor,
        past_key_values: Cache,
        output_attentions: bool,
     ):
        if self.config._attn_implementation == "flash_attention_2":
            if attention_mask is not None and 0.0 in attention_mask:
                return attention_mask
            return None

        # For SDPA, when possible, we will rely on its `is_causal` argument instead of its `attn_mask` argument, in
        # order to dispatch on Flash Attention 2. This feature is not compatible with static cache, as SDPA will fail
        # to infer the attention mask.
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        using_static_cache = isinstance(past_key_values, StaticCache)

        # When output attentions is True, sdpa implementation's forward method calls the eager implementation's forward
        if self.config._attn_implementation == "sdpa" and not using_static_cache and not output_attentions:
            if AttentionMaskConverter._ignore_causal_mask_sdpa(
                attention_mask,
                inputs_embeds=input_tensor,
                past_key_values_length=past_seen_tokens,
                is_training=self.training,
            ):
                return None

        dtype, device = input_tensor.dtype, input_tensor.device
        min_dtype = torch.finfo(dtype).min
        sequence_length = input_tensor.shape[1]
        if using_static_cache:
            target_length = past_key_values.get_max_length()
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else past_seen_tokens + sequence_length + 1
            )

        # In case the provided `attention` mask is 2D, we generate a causal mask here (4D).
        causal_mask = _prepare_4d_causal_attention_mask_with_cache_position(
            attention_mask,
            sequence_length=sequence_length,
            target_length=target_length,
            dtype=dtype,
            device=device,
            min_dtype=min_dtype,
            cache_position=cache_position,
            batch_size=input_tensor.shape[0],
        )

        if (
            self.config._attn_implementation == "sdpa"
            and attention_mask is not None
            and attention_mask.device.type == "cuda"
            and not output_attentions
        ):
            # Attend to all tokens in fully masked rows in the causal_mask, for example the relevant first rows when
            # using left padding. This is required by F.scaled_dot_product_attention memory-efficient attention path.
            # Details: https://github.com/pytorch/pytorch/issues/110213
            causal_mask = AttentionMaskConverter._unmask_unattended(causal_mask, min_dtype)

        return causal_mask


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


class Qwen2VLForConditionalGeneration_ours(Qwen2VLForConditionalGeneration):

    def __init__(self, config):

            super().__init__(config)
            self.model = Qwen2VLModel_Ours(config)
            
            self.pruner_layer = 2

            self.current_retention_ratio = 0.75 
            self.bg_attn_ratio = 0.5  

            

    @add_start_docstrings_to_model_forward(QWEN2_VL_INPUTS_DOCSTRING)
    @replace_return_docstrings(output_type=Qwen2VLCausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        keep_indices: Optional[torch.Tensor] = None,

    ) -> Union[Tuple, Qwen2VLCausalLMOutputWithPast]:
        r"""
        

        Returns:
            
        """

        
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        select_pixel = False

        if inputs_embeds is None:
            inputs_embeds = self.model.embed_tokens(input_ids)
            if pixel_values is not None:
                select_pixel = True
                pixel_values = pixel_values.type(self.visual.get_dtype())
                image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
                image_mask = (input_ids == self.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
                image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

            if pixel_values_videos is not None:
                pixel_values_videos = pixel_values_videos.type(self.visual.get_dtype())
                video_embeds = self.visual(pixel_values_videos, grid_thw=video_grid_thw)
                video_mask = (input_ids == self.config.video_token_id).unsqueeze(-1).expand_as(inputs_embeds)
                video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

            if attention_mask is not None:
                attention_mask = attention_mask.to(inputs_embeds.device)
                
        if position_ids is None and input_ids is not None:
            position_ids, _ = self.get_rope_index(input_ids, image_grid_thw, video_grid_thw, attention_mask)

        if select_pixel:
            if input_ids.shape[0] > 1:
                raise NotImplementedError("only support batch_size=1.")
            
        current_block_start = None
        current_block_end = None
        if select_pixel  and self.pruner_layer >= 0:
            visual_blocks_for_attn = find_visual_token_blocks(input_ids[0], self.config.image_token_id)
            if len(visual_blocks_for_attn) > 0:
                current_block_start, current_block_end = visual_blocks_for_attn[-1]

       
        text_query_indices = None
        if select_pixel and input_ids is not None:
            text_query_indices = (input_ids[0] != self.config.image_token_id).nonzero(as_tuple=True)[0]

        outputs = self.model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            pruner_layer=self.pruner_layer,
            keep_indices=keep_indices,
            current_block_start=current_block_start,
            current_block_end=current_block_end,
            text_query_indices=text_query_indices,
            current_retention_ratio=self.current_retention_ratio,
            bg_attn_ratio=self.bg_attn_ratio,

        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)
        
        logits = logits.float()

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return Qwen2VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=rope_deltas,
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

