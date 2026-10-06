from typing import Optional

import torch
import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer, checkpoint_seq

from imfcs_pytorch.model.transformer.components.patch_embed import PatchEmbed3D


class TimmStatsTokenViT(VisionTransformer):
    def __init__(self, in_chans: int = 3, embed_dim: int = 768, **kwargs):  
        super().__init__(in_chans=in_chans, embed_dim=embed_dim, **kwargs)  
  
        self.stats_proj = nn.Linear(  
            in_features=2 * in_chans, out_features=embed_dim, bias=False  
        )  

        self.num_prefix_tokens += 1  
        if kwargs.get('global_pool') == 'map':
            self.pool_include_prefix = True

    def forward_features(  
        self,  
        x: torch.Tensor,  
        attn_mask: Optional[torch.Tensor] = None,  
        is_causal: bool = False,  
    ) -> torch.Tensor:  
        # 1. Compute Input Stats
        _mean = torch.mean(x, dim=[2, 3, 4])  
        _std = torch.std(x, dim=[2, 3, 4])  
  
        # 2. Normalize Input
        x = (x - _mean.view(*_mean.shape, 1, 1, 1)) / (  
            _std.view(*_std.shape, 1, 1, 1) + 1e-9  
        )  
  
        # 3. Project Stats to Token
        stats_token = self.stats_proj(torch.cat([_mean, _std], dim=1)).unsqueeze(1)  
  
        # 4. Patching and Positional Embedding
        x = self.patch_embed(x)
        x = self._pos_embed(x)  
  
        # 5. Inject Stats Token 
        orig_num_prefix = self.num_prefix_tokens - 1
        x = torch.cat(  
            [  
                x[:, :orig_num_prefix],  
                stats_token,  
                x[:, orig_num_prefix:],  
            ],  
            dim=1,  
        )  
  
        # 6. Proceed with standard timm pipeline
        x = self.patch_drop(x)  
        x = self.norm_pre(x)  
  
        if attn_mask is not None or is_causal:  
            for blk in self.blocks:  
                x = blk(x, attn_mask=attn_mask, is_causal=is_causal)  
        elif self.grad_checkpointing and not torch.jit.is_scripting():  
            x = checkpoint_seq(self.blocks, x)  
        else:  
            x = self.blocks(x)  
  
        x = self.norm(x)  
        return x  


def build_timm_vit_predictor(
    num_pixels: int,
    num_frames: int,
    num_outputs: int,
    patch_size: int,
    patch_tubelet_size: int,
    embed_dim: int,
    num_attn_blocks: int,
    attn_blocks_num_attn_heads: int,
    attn_block_mlp_ratio: float = 4.0,
    attn_block_projection_dropout: float = 0.0,
    attn_block_attention_dropout: float = 0.0,
    norm_layer: str = "LN",
    in_channels: int = 1,
    attn_block_qkv_bias: bool = False,
    predictor: str = "attn_pool",
    num_register_tokens: int = 0,
    freeze_encoder: bool = False,
) -> nn.Module:
    """Builder for the timm-based StatsToken ViT predictor."""

    # 1. Map String Predictor -> timm global_pool type
    if predictor == "global_avg_pool":
        global_pool = "avg"
        use_cls_token = False
    elif predictor == "cls_token":
        global_pool = "token"
        use_cls_token = True
    elif predictor == "attn_pool":
        global_pool = "map"
        use_cls_token = False
    else:
        raise ValueError(f"Unsupported 'pure timm' predictor type: {predictor}")

    # 2. Map Norm Layer
    if norm_layer.lower() in ["ln", "layernorm", "nn.layernorm"]:
        norm_layer_cls = nn.LayerNorm
    elif norm_layer.lower() in ["rms", "rmsnorm", "nn.rmsnorm"]:
        norm_layer_cls = nn.RMSNorm
    elif norm_layer.lower() in ["i", "identity", "nn.identity"]:
        norm_layer_cls = nn.Identity
    else:
        raise ValueError(f"norm_layer must be in ['ln', 'rms', 'i']. Got {norm_layer}")

    # 3. Create a wrapper for PatchEmbed3D to attach timm-required attributes
    def embed_layer_wrapper(**kwargs):
        embed = PatchEmbed3D(
            patch_size=patch_size,
            tubelet_size=patch_tubelet_size,
            in_chans=in_channels,
            embed_dim=embed_dim,
        )
        # timm relies on num_patches to build the correct size of positional embeddings
        grid_size = num_pixels // patch_size
        embed.num_patches = (num_frames // patch_tubelet_size) * (grid_size * grid_size)
        embed.grid_size = (grid_size, grid_size)
        return embed

    # 4. Freeze logic (disable dropouts if frozen)
    if freeze_encoder:
        attn_block_projection_dropout = 0.0
        attn_block_attention_dropout = 0.0

    # 5. Build the Model
    model = TimmStatsTokenViT(
        img_size=num_pixels,
        patch_size=patch_size,
        in_chans=in_channels,
        num_classes=num_outputs,
        embed_dim=embed_dim,
        depth=num_attn_blocks,
        num_heads=attn_blocks_num_attn_heads,
        mlp_ratio=attn_block_mlp_ratio,
        qkv_bias=attn_block_qkv_bias,
        proj_drop_rate=attn_block_projection_dropout,
        attn_drop_rate=attn_block_attention_dropout,
        norm_layer=norm_layer_cls,
        reg_tokens=num_register_tokens,
        global_pool=global_pool,
        class_token=use_cls_token,
        embed_layer=embed_layer_wrapper,
        pos_embed="learn",
    )

    # 6. Freeze Encoder Weights (Keep Head/Pooler un-frozen)
    if freeze_encoder:
        for name, param in model.named_parameters():
            # timm usually names the classifier 'head' and the attention pooler 'attn_pool'
            if "head" not in name and "attn_pool" not in name and "fc_norm" not in name:
                param.requires_grad = False

    return model
