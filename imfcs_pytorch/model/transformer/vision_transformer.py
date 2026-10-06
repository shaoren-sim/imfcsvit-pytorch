"""This is a port of the Vision Transformer (ViT) architecture used in the V-JEPA paper. The motivation here was to try starting with a ViT model designed and proven in the field of video data. We should note that V-JEPA is a self-supervised method, so directly applying these models directly on downsteam fully-supervised task (like classification or regression) might not be ideal.

See source implementation from https://github.com/facebookresearch/jepa

Further modifications were applied based on the VideoMAEv2 implementation (https://github.com/OpenGVLab/VideoMAEv2), which provides more customizability via features like stochastic depth (drop-path), learned positional embeddings, CLS tokens etc.
"""

import math
import torch
import torch.nn as nn

from imfcs_pytorch.model.transformer.components.initialization import (
    trunc_normal_,
)
from imfcs_pytorch.model.transformer.components.patch_embed import (
    DilatedPatchEmbed3D,
    PatchEmbed,
    PatchEmbed3D,
)
from imfcs_pytorch.model.transformer.components.blocks import Block
from imfcs_pytorch.model.transformer.components.pos_embed import (
    get_1d_sincos_pos_embed,
    get_2d_sincos_pos_embed,
    get_3d_sincos_pos_embed,
)
from imfcs_pytorch.model.transformer.prediction import (
    AttentivePredictor,
    GlobalAveragePoolingPredictor,
    ClassTokenPredictor,
    DinoBERTHead,
)

# Typing-specific imports
from typing import List, Union


def apply_masks(
    x: torch.Tensor, masks: List[torch.Tensor], concat: bool = True
) -> Union[List[torch.Tensor], torch.Tensor]:
    """Apply masking over tensor.

    Args:
        x (torch.Tensor): tensor of shape [B (batch-size), N (num-patches), D (feature-dim)]
        masks (List[torch.Tensor]): list of tensors of shape [B, K] containing indices of K patches in [N] to keep
        concat (bool, optional): Whether to return as a Tensor (True) or list of Tensors (False). Defaults to True.

    Returns:
        Union[List[torch.Tensor], torch.Tensor]: Masked tensors.
    """
    all_x = []
    for m in masks:
        mask_keep = m.unsqueeze(-1).repeat(1, 1, x.size(-1))
        all_x += [torch.gather(x, dim=1, index=mask_keep)]
    if not concat:
        return all_x

    return torch.cat(all_x, dim=0)


class VisionTransformer(nn.Module):
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        num_frames: int = 1,
        tubelet_size: int = 2,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: float = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
        init_std: float = 0.02,
        out_layers: nn.Module = None,
        uniform_power: bool = False,
        use_cls_token: bool = False,
        use_dilated_patching: bool = False,
        num_register_tokens: int = 0,
        pos_embedding: str = "sincos",
        **kwargs,
    ):
        """ViT constructor.

        Based on the V-JEPA codebase with modifications from the VideoMAEv2 codebase.

        Args:
            img_size (int, optional): Number of pixels-per-side of the input image-stack/video. Defaults to 224.
            patch_size (int, optional):The spatial size of patches. In pixels-per-side. For example, a 3x3 input with a `patch_size` of 3 will result in a single spatial patch. Defaults to 16.
            num_frames (int, optional): Number of frames in the input image-stack/video. If `num_frames > 1`, ViT will be initialized for video input, otherwise initialized as a standard ViT with 2D patching. Defaults to 1.
            tubelet_size (int, optional): The temporal size of patches, in terms of frames. For example, a 2500 frame input image stack with a `patch_tubelet_size` of 100 will result in 25 patches temporally. Defaults to 2.
            in_chans (int, optional): Channel dimension of input image stack/video. Defaults to 3.
            embed_dim (int, optional): Embedding dimension size. Patching conv layer will cast input into a signal with `embed_dim` channels. Defaults to 768.
            depth (int, optional): Number of attention blocks to stack. Defaults to 12.
            num_heads (int, optional): Number of attention heads per attention block. Defaults to 12.
            mlp_ratio (float, optional): MLP expansion factor, giving an MLP dimension of dim * mlp_ratio. Defaults to 4.0.
            qkv_bias (bool, optional): Whether to use a bias in the Q/K/V linear layer. Defaults to True.
            qk_scale (_type_, optional): Scaling factor to apply for QK vector. Defaults to None, which is the sqrt(dim//num_heads).
            drop_rate (float, optional): Dropout probability for projection MLP layers in attention blocks. Defaults to 0.0.
            attn_drop_rate (float, optional): Dropout probability for attention MLP layers in attention blocks. Defaults to 0.0.
            norm_layer (_type_, optional): Norm-layer. Defaults to nn.LayerNorm.
            init_std (float, optional): Initialization standard deviation (initialization is based on a normal distribution). Defaults to 0.02.
            out_layers (nn.Module, optional): Blocks to return as outputs, generally only used for multiscale tasks. Defaults to None, where only the final layer will be output.
            uniform_power (bool, optional): Whether to apply uniform power scaling to the positional embeddings. Defaults to False.
            use_cls_token (bool, optional): Whether to prepend a CLS token to the token dimension (1). Defaults to False.
            num_register_tokens (int, optional): Number of register tokens to add. These tokens will be discarded after the forward pass. See https://arxiv.org/abs/2309.16588. Defaults to 0, i.e. no register tokens.
            pos_embedding (str, optional): Type of positional encoding to use. Can be ["sincos", "learned", None]. Defaults to "sincos".
        """
        super().__init__()
        self.num_features = self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.out_layers = out_layers

        self.input_size = img_size
        self.patch_size = patch_size

        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.is_video = num_frames > 1
        self.use_cls_token = use_cls_token

        grid_size = self.input_size // self.patch_size
        grid_depth = self.num_frames // self.tubelet_size

        # Tokenize pixels with convolution
        if self.is_video:
            if not use_dilated_patching:
                self.patch_embed = PatchEmbed3D(
                    patch_size=patch_size,
                    tubelet_size=tubelet_size,
                    in_chans=in_chans,
                    embed_dim=embed_dim,
                )
                self.num_patches = (
                    (num_frames // tubelet_size)
                    * (img_size // patch_size)
                    * (img_size // patch_size)
                )
            else:
                # Implementation of dilated patching
                self.patch_embed = DilatedPatchEmbed3D(
                    input_frames=num_frames,
                    patch_size=patch_size,
                    tubelet_size=tubelet_size,
                    in_chans=in_chans,
                    embed_dim=embed_dim,
                )
                self.num_patches = self.patch_embed.compute_num_patches(self.input_size)
        else:
            self.patch_embed = PatchEmbed(
                patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim
            )
            self.num_patches = (img_size // patch_size) * (img_size // patch_size)

        # If cls_token is requested, prepare the token.
        if self.use_cls_token:
            # Initialize the learnable CLS token
            # Initialization as per timm ViT model.
            self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
            nn.init.normal_(self.cls_token, std=init_std)
            # Add 1 to the number of patches, reflecting the CLS token added at index 0.
            self.num_patches += 1
        else:
            self.cls_token = None

        assert num_register_tokens >= 0
        if num_register_tokens >= 1:
            self.register_tokens = nn.Parameter(
                torch.zeros(1, num_register_tokens, embed_dim)
            )
            self.num_register_tokens = num_register_tokens
        else:
            self.register_tokens = None
            self.num_register_tokens = None

        # Position embedding
        self.uniform_power = uniform_power
        if pos_embedding == "none":
            self.pos_embed = None
        else:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, self.num_patches, embed_dim), requires_grad=False
            )

        # Attention Blocks
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    act_layer=nn.GELU,
                    attn_drop=attn_drop_rate,
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)

        # ------ initialize weights
        self.init_std = init_std
        if self.pos_embed is not None:
            if pos_embedding == "sincos":
                self._init_sincos_pos_embed(self.pos_embed.data)  # sincos pos-embed
            elif pos_embedding == "learned":
                # TODO: Check to see if we need to force `self.pos_embed` to `requires_grad`
                trunc_normal_(self.pos_embed.data, std=self.init_std)
                self.pos_embed.requires_grad = True
        self.apply(self._init_weights)
        self._rescale_blocks()

    def _init_sincos_pos_embed(self, pos_embed):
        embed_dim = pos_embed.size(-1)
        grid_size = self.input_size // self.patch_size
        if self.is_video:
            grid_depth = self.num_frames // self.tubelet_size
            if grid_size == 1:
                sincos = get_1d_sincos_pos_embed(
                    embed_dim=embed_dim,
                    grid_size=grid_depth,
                    cls_token=self.use_cls_token,
                )
            else:
                sincos = get_3d_sincos_pos_embed(
                    embed_dim,
                    grid_size,
                    grid_depth,
                    cls_token=self.use_cls_token,
                    uniform_power=self.uniform_power,
                )
        else:
            sincos = get_2d_sincos_pos_embed(
                embed_dim, grid_size, cls_token=self.use_cls_token
            )
        pos_embed.copy_(torch.from_numpy(sincos).float().unsqueeze(0))

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=self.init_std)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv3d):
            trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _rescale_blocks(self):
        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        for layer_id, layer in enumerate(self.blocks):
            rescale(layer.attn.proj.weight.data, layer_id + 1)
            rescale(layer.mlp.fc2.weight.data, layer_id + 1)

    def get_num_layers(self):
        return len(self.blocks)

    def no_weight_decay(self):
        return {}

    def prepare_tokens(self, x: torch.Tensor):
        """Helper function that handles the creation of tokens.

        Performs patch embedding and addition of positional embedding.

        Shared across the forward method and all attention visualization schemes."""
        # Tokenize input
        pos_embed = self.pos_embed
        if pos_embed is not None:
            pos_embed = self.interpolate_pos_encoding(x, pos_embed)
        x = self.patch_embed(x)

        # If CLS token is in-use, prepend to token dimension.
        if self.use_cls_token:
            # Repeat CLS token over every element in the batch.
            x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)

        if pos_embed is not None:
            x += pos_embed

        # Add register tokens as per DINOv2
        # https://github.com/facebookresearch/dinov2/blob/main/dinov2/models/vision_transformer.py#L222
        # For simplicity and compatibility with predictor heads, append to the end for easy slicing.
        if self.register_tokens is not None:
            x = torch.cat(
                (
                    x,
                    self.register_tokens.expand(x.shape[0], -1, -1),
                ),
                dim=1,
            )

        return x

    def forward(self, x, masks=None):
        """
        :param x: input image/video
        :param masks: indices of patch tokens to mask (remove)
        """
        x = self.prepare_tokens(x)
        B, N, D = x.shape

        # Mask away unwanted tokens (if masks provided)
        if masks is not None:
            if not isinstance(masks, list):
                masks = [masks]
            x = apply_masks(x, masks)
            masks = torch.cat(masks, dim=0)

        # Fwd prop
        outs = []
        for i, blk in enumerate(self.blocks):
            x = blk(x, mask=masks)
            if self.out_layers is not None and i in self.out_layers:
                outs.append(self.norm(x))

        if self.out_layers is not None:
            return outs

        if self.norm is not None:
            x = self.norm(x)

        # If register tokens are used, discard them
        if self.register_tokens is not None:
            return x[:, : -self.num_register_tokens, :]

        return x

    def get_last_layer_attention(self, x, masks=None):
        """Attention visualization method to produce attention maps for each head at the last layer."""
        x = self.prepare_tokens(x)
        B, N, D = x.shape

        # Mask away unwanted tokens (if masks provided)
        if masks is not None:
            if not isinstance(masks, list):
                masks = [masks]
            x = apply_masks(x, masks)
            masks = torch.cat(masks, dim=0)

        # Fwd prop
        for blk in self.blocks:
            x, attn = blk.forward(x, mask=masks, return_attention=True)

        # If register tokens are used, discard them
        if self.register_tokens is not None:
            return attn[:, :, : -self.num_register_tokens, : -self.num_register_tokens]

        return attn

    def get_attention_rollout(self, x, masks=None):
        """
        :param x: input image/video
        :param masks: indices of patch tokens to mask (remove)
        """
        x = self.prepare_tokens(x)
        B, N, D = x.shape

        # Mask away unwanted tokens (if masks provided)
        if masks is not None:
            if not isinstance(masks, list):
                masks = [masks]
            x = apply_masks(x, masks)
            masks = torch.cat(masks, dim=0)

        # Follow description in original ViT paper (https://arxiv.org/pdf/2010.11929)
        # section D.8 in appendix
        attentions = None
        for blk in self.blocks:
            x, attn = blk.forward(x, mask=masks, return_attention=True)
            # "Briefly, we averaged attention weights of ViT- L/16 across all heads"
            if attentions is None:
                attentions = attn.mean(axis=1)
            else:
                # "and then recursively multiplied the weight matrices of all layers."
                attentions = torch.matmul(attentions, attn.mean(axis=1))

        # If register tokens are used, discard them
        if self.register_tokens is not None:
            return attn[:, :, : -self.num_register_tokens, : -self.num_register_tokens]

        return attentions

    def interpolate_pos_encoding(self, x, pos_embed):
        _, N, dim = pos_embed.shape

        if self.is_video:
            # If pos_embed already corret size, just return
            _, _, T, H, W = x.shape
            if H == self.input_size and W == self.input_size and T == self.num_frames:
                return pos_embed

            # Convert depth, height, width of input to be measured in patches
            # instead of pixels/frames
            T = T // self.tubelet_size
            H = H // self.patch_size
            W = W // self.patch_size

            # Compute the initialized shape of the positional embedding measured
            # in patches
            N_t = self.num_frames // self.tubelet_size
            N_h = N_w = self.input_size // self.patch_size
            assert N_h * N_w * N_t == N, "Positional embedding initialized incorrectly"

            # Compute scale factor for spatio-temporal interpolation
            scale_factor = (T / N_t, H / N_h, W / N_w)

            pos_embed = nn.functional.interpolate(
                pos_embed.reshape(1, N_t, N_h, N_w, dim).permute(0, 4, 1, 2, 3),
                scale_factor=scale_factor,
                mode="trilinear",
            )
            pos_embed = pos_embed.permute(0, 2, 3, 4, 1).view(1, -1, dim)
            return pos_embed

        else:
            # If pos_embed already corret size, just return
            _, _, H, W = x.shape
            if H == self.input_size and W == self.input_size:
                return pos_embed

            # Compute scale factor for spatial interpolation
            npatch = (H // self.patch_size) * (W // self.patch_size)
            scale_factor = math.sqrt(npatch / N)

            pos_embed = nn.functional.interpolate(
                pos_embed.reshape(1, int(math.sqrt(N)), int(math.sqrt(N)), dim).permute(
                    0, 3, 1, 2
                ),
                scale_factor=scale_factor,
                mode="bicubic",
            )
            pos_embed = pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
            return pos_embed


def build_vit_pretrain(
    num_pixels: int,
    num_frames: int,
    num_outputs: int,
    patch_size: int,
    patch_tubelet_size: int,
    embed_dim: int,
    num_attn_blocks: int,
    attn_blocks_num_attn_heads: int,
    attn_block_mlp_ratio: int = 4,
    attn_block_qk_scale: float = None,
    attn_block_projection_dropout: float = 0.0,
    attn_block_attention_dropout: float = 0.0,
    pos_embedding: str = "sincos",
    norm_layer: str = "LN",
    in_channels: int = 1,
    attn_block_qkv_bias: bool = False,
    initialization_stdev: float = 0.02,
    pos_embed_uniform_power: bool = False,
    predictor: str = "attn_pool",
    num_register_tokens: int = 0,
) -> nn.Module:
    """Builder for a feature-extractor-based ViT model. This should be used for pretraining tasks through self-supervision, or potentially for feature-dependent tasks like clustering.

    Args:
        num_pixels (int): Number of pixels-per-side of the input image-stack/video.
        num_frames (int): Number of frames in the input image-stack/video.
        num_outputs (int): Number of output neurons. Generally correesponds to the number of classification classes or regression targets.
        patch_size (int): The spatial size of patches. In pixels-per-side. For example, a 3x3 input with a `patch_size` of 3 will result in a single spatial patch.
        patch_tubelet_size (int): The temporal size of patches, in terms of frames. For example, a 2500 frame input image stack with a `patch_tubelet_size` of 100 will result in 25 patches temporally.
        embed_dim (int): Embedding dimension size. Patching conv layer will cast input into a signal with `embed_dim` channels.
        num_attn_blocks (int): Number of attention blocks to stack. Sometimes referenced as `depth` in other constructors.
        attn_blocks_num_attn_heads (int): Number of attention heads per attention block.
        attn_block_mlp_ratio (int, optional): MLP expansion factor, giving an MLP dimension of dim * mlp_ratio. Defaults to 4.0.
        attn_block_qk_scale (float, optional): Scaling factor to apply for QK vector. Defaults to None, which is the sqrt(dim//num_heads).
        attn_block_projection_dropout (float, optional): Dropout probability for projection MLP layers in attention blocks. Defaults to 0.0.
        attn_block_attention_dropout (float, optional): Dropout probability for attention MLP layers in attention blocks. Defaults to 0.0.
        pos_embedding (str, optional): Type of positional encoding to use. Can be ["sincos", "learned", None]. Defaults to "sincos".
        norm_layer (str, optional): Norm-layer identifier string. Defaults to "LN", i.e. nn.LayerNorm.
        in_channels (int, optional): Channel dimension of input image stack/video. Defaults to 1.
        attn_block_qkv_bias (bool, optional): Whether to use a bias in the Q/K/V linear layer. Defaults to False.
        initialization_stdev (float, optional):  Initialization standard deviation (initialization is based on a normal distribution). Defaults to 0.02.
        pos_embed_uniform_power (bool, optional): Whether to apply uniform power scaling to the positional embeddings. Defaults to False.
        predictor (str, optional): Method used for prediction. Can be ["global_avg_pool", "attn_pool", "cls_token"]. Defaults to "attn_pool".
        num_register_tokens (int, optional): Number of register tokens to add. These tokens will be discarded after the forward pass. See https://arxiv.org/abs/2309.16588. Defaults to 0, i.e. no register tokens.

    Raises:
        ValueError: Invalid initialization arguments.

    Returns:
        nn.Module: Constructed ViT predictor in the form of a ViT -> PredictionHead.
    """
    if predictor.lower() not in ["global_avg_pool", "attn_pool", "cls_token"]:
        raise ValueError(
            f'predictor must be in ["global_avg_pool", "attn_pool", "cls_token"]. Got {predictor}'
        )

    if pos_embedding.lower() not in ["sincos", "learned", "none"]:
        raise ValueError(
            f'pos_embedding must be in ["sincos", "learned", "none"]. Got {pos_embedding}'
        )

    if patch_size > num_pixels:
        raise ValueError("Patch size cannot exceed number of pixels.")

    # Convert norm_layer string identifier to nn.Module component.
    if norm_layer.lower() in ["ln", "layernorm", "nn.layernorm"]:
        norm_layer = nn.LayerNorm
    elif norm_layer.lower() in ["i", "identity", "nn.identity"]:
        norm_layer = nn.Identity
    else:
        raise ValueError(f"norm_layer must be in ['ln', 'i']. Got {norm_layer}")

    # Build ViT.
    class VisionTransformerFeatureExtractor(nn.Module):
        def __init__(self):
            super().__init__()
            # Build ViT Encoder.
            self.encoder = VisionTransformer(
                img_size=num_pixels,
                patch_size=patch_size,
                num_frames=num_frames,
                tubelet_size=patch_tubelet_size,
                in_chans=in_channels,
                embed_dim=embed_dim,
                depth=num_attn_blocks,
                num_heads=attn_blocks_num_attn_heads,
                mlp_ratio=attn_block_mlp_ratio,
                qkv_bias=attn_block_qkv_bias,
                qk_scale=attn_block_qk_scale,
                drop_rate=attn_block_projection_dropout,
                attn_drop_rate=attn_block_attention_dropout,
                norm_layer=norm_layer,
                init_std=initialization_stdev,
                out_layers=None,
                uniform_power=pos_embed_uniform_power,
                use_cls_token=(predictor in ["cls_token", "dinobert"]),
                num_register_tokens=num_register_tokens,
                pos_embedding=pos_embedding,
            )

            # Initialize feature extractor layer.
            if predictor == "attn_pool":
                self.feature_extractor = AttentivePredictor(
                    embed_dim=self.encoder.embed_dim,
                    num_heads=self.encoder.num_heads,
                    depth=1,
                    num_outputs=num_outputs,
                )
            elif predictor == "global_avg_pool":
                self.feature_extractor = GlobalAveragePoolingPredictor(
                    embed_dim=self.encoder.embed_dim,
                    num_outputs=num_outputs,
                )
            elif predictor == "cls_token":
                self.feature_extractor = ClassTokenPredictor(
                    embed_dim=self.encoder.embed_dim,
                    num_outputs=num_outputs,
                )
            elif predictor == "dinobert":
                self.feature_extractor = DinoBERTHead(
                    embed_dim=self.encoder.embed_dim,
                    num_outputs=num_outputs,
                )
            self.predictor = predictor

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.encoder(x)
            return self.feature_extractor.forward_features(x)

    # Merge encoder/predictor into simple sequential model.
    return VisionTransformerFeatureExtractor()


def built_vit_predictor(
    num_pixels: int,
    num_frames: int,
    num_outputs: int,
    patch_size: int,
    patch_tubelet_size: int,
    embed_dim: int,
    num_attn_blocks: int,
    attn_blocks_num_attn_heads: int,
    attn_block_mlp_ratio: int = 4,
    attn_block_qk_scale: float = None,
    attn_block_projection_dropout: float = 0.0,
    attn_block_attention_dropout: float = 0.0,
    pos_embedding: str = "sincos",
    norm_layer: str = "LN",
    in_channels: int = 1,
    attn_block_qkv_bias: bool = False,
    initialization_stdev: float = 0.02,
    pos_embed_uniform_power: bool = False,
    predictor: str = "attn_pool",
    num_register_tokens: int = 0,
    use_dilated_patching: bool = False,
    freeze_encoder: bool = False,
) -> nn.Module:
    """Builder for a prediction-based ViT model. This should be used for downstream tasks like regression/classification, or for fine-tuning a pretrained model.

    Args:
        num_pixels (int): Number of pixels-per-side of the input image-stack/video.
        num_frames (int): Number of frames in the input image-stack/video.
        num_outputs (int): Number of output neurons. Generally correesponds to the number of classification classes or regression targets.
        patch_size (int): The spatial size of patches. In pixels-per-side. For example, a 3x3 input with a `patch_size` of 3 will result in a single spatial patch.
        patch_tubelet_size (int): The temporal size of patches, in terms of frames. For example, a 2500 frame input image stack with a `patch_tubelet_size` of 100 will result in 25 patches temporally.
        embed_dim (int): Embedding dimension size. Patching conv layer will cast input into a signal with `embed_dim` channels.
        num_attn_blocks (int): Number of attention blocks to stack. Sometimes referenced as `depth` in other constructors.
        attn_blocks_num_attn_heads (int): Number of attention heads per attention block.
        attn_block_mlp_ratio (int, optional): MLP expansion factor, giving an MLP dimension of dim * mlp_ratio. Defaults to 4.0.
        attn_block_qk_scale (float, optional): Scaling factor to apply for QK vector. Defaults to None, which is the sqrt(dim//num_heads).
        attn_block_projection_dropout (float, optional): Dropout probability for projection MLP layers in attention blocks. Defaults to 0.0.
        attn_block_attention_dropout (float, optional): Dropout probability for attention MLP layers in attention blocks. Defaults to 0.0.
        pos_embedding (str, optional): Type of positional encoding to use. Can be ["sincos", "learned", None]. Defaults to "sincos".
        norm_layer (str, optional): Norm-layer identifier string. Defaults to "LN", i.e. nn.LayerNorm.
        in_channels (int, optional): Channel dimension of input image stack/video. Defaults to 1.
        attn_block_qkv_bias (bool, optional): Whether to use a bias in the Q/K/V linear layer. Defaults to False.
        initialization_stdev (float, optional):  Initialization standard deviation (initialization is based on a normal distribution). Defaults to 0.02.
        pos_embed_uniform_power (bool, optional): Whether to apply uniform power scaling to the positional embeddings. Defaults to False.
        predictor (str, optional): Method used for prediction. Can be ["global_avg_pool", "attn_pool", "cls_token", "dinobert"]. Defaults to "attn_pool".
        num_register_tokens (int, optional): Number of register tokens to add. These tokens will be discarded after the forward pass. See https://arxiv.org/abs/2309.16588. Defaults to 0, i.e. no register tokens.
        freeze_encoder (bool, optional): Whether to freeze the weights of the encoder. Generally used for linear probing experiments. Defaults to False, i.e. the finetuning phase.

    Raises:
        ValueError: Invalid initialization arguments.

    Returns:
        nn.Module: Constructed ViT predictor in the form of a ViT -> PredictionHead.
    """
    if predictor.lower() not in [
        "global_avg_pool",
        "attn_pool",
        "cls_token",
        "dinobert",
    ]:
        raise ValueError(
            f'predictor must be in ["global_avg_pool", "attn_pool", "cls_token", "dinobert"]. Got {predictor}'
        )

    if pos_embedding.lower() not in ["sincos", "learned", "none"]:
        raise ValueError(
            f'pos_embedding must be in ["sincos", "learned", "none"]. Got {pos_embedding}'
        )

    if patch_size > num_pixels:
        raise ValueError("Patch size cannot exceed number of pixels.")

    # Convert norm_layer string identifier to nn.Module component.
    if norm_layer.lower() in ["ln", "layernorm", "nn.layernorm"]:
        norm_layer = nn.LayerNorm
    elif norm_layer.lower() in ["rms", "rmsnorm", "nn.rmsnorm"]:
        norm_layer = nn.RMSNorm
    elif norm_layer.lower() in ["i", "identity", "nn.identity"]:
        norm_layer = nn.Identity
    else:
        raise ValueError(f"norm_layer must be in ['ln', 'i']. Got {norm_layer}")

    # For frozen encoders, disable dropout.
    if freeze_encoder:
        attn_block_projection_dropout = 0.0
        attn_block_attention_dropout = 0.0

    # Build ViT.
    class VisionTransformerPredictor(nn.Module):
        def __init__(self):
            super().__init__()
            # Build ViT Encoder
            self.encoder = VisionTransformer(
                img_size=num_pixels,
                patch_size=patch_size,
                num_frames=num_frames,
                tubelet_size=patch_tubelet_size,
                in_chans=in_channels,
                embed_dim=embed_dim,
                depth=num_attn_blocks,
                num_heads=attn_blocks_num_attn_heads,
                mlp_ratio=attn_block_mlp_ratio,
                qkv_bias=attn_block_qkv_bias,
                qk_scale=attn_block_qk_scale,
                drop_rate=attn_block_projection_dropout,
                attn_drop_rate=attn_block_attention_dropout,
                norm_layer=norm_layer,
                init_std=initialization_stdev,
                out_layers=None,
                uniform_power=pos_embed_uniform_power,
                use_cls_token=(predictor in ["cls_token", "dinobert"]),
                use_dilated_patching=use_dilated_patching,
                num_register_tokens=num_register_tokens,
                pos_embedding=pos_embedding,
            )

            # Initialize feature extractor layer.
            if predictor == "attn_pool":
                self.prediction_head = AttentivePredictor(
                    embed_dim=self.encoder.embed_dim,
                    num_heads=self.encoder.num_heads,
                    depth=1,
                    num_outputs=num_outputs,
                )
                self.output_dim = self.encoder.embed_dim
            elif predictor == "global_avg_pool":
                self.prediction_head = GlobalAveragePoolingPredictor(
                    embed_dim=self.encoder.embed_dim,
                    num_outputs=num_outputs,
                )
                self.output_dim = self.encoder.embed_dim
            elif predictor == "cls_token":
                self.prediction_head = ClassTokenPredictor(
                    embed_dim=self.encoder.embed_dim,
                    num_outputs=num_outputs,
                )
                self.output_dim = self.encoder.embed_dim
            elif predictor == "dinobert":
                self.prediction_head = DinoBERTHead(
                    embed_dim=self.encoder.embed_dim,
                    num_outputs=num_outputs,
                )
                self.output_dim = self.encoder.embed_dim * 2

            self.predictor = predictor

        def forward_features(self, x: torch.Tensor) -> torch.Tensor:
            x = self.encoder(x)
            return self.prediction_head.forward_features(x)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.encoder(x)
            return self.prediction_head(x)

    model = VisionTransformerPredictor()

    # Freeze the encoder if linear-probing is requested.
    if freeze_encoder:
        for param in model.encoder.parameters():
            param.requires_grad = False

    # Merge encoder/predictor into simple sequential model.
    return model


if __name__ == "__main__":
    # This runs a basic test that attempts to compile the model to check if it works.
    # The values shown here are based on the original config file for ImFCSNet provided in the official Github page (https://github.com/ImagingFCS/ImFCS_FCSNet_ImFCSNet/blob/master/imfcsnet/Configurations/CNN.py)

    # Generate the input. By default, this should be of shape (1, 2500, 3, 3) -> (C, T, H, W). Add the batch dimension.
    input_arr = torch.randn(1, 2500, 3, 3).unsqueeze(0)
    print(f"Input: {input_arr.size()}")

    # Wrapped as a whole model.
    print("Testing a whole V-JEPA-ViT.")
    encoder = VisionTransformer(
        img_size=3,
        patch_size=3,
        num_frames=2500,
        tubelet_size=200,
        in_chans=1,
        embed_dim=192,  # 192 is the default for ViT-T
        depth=12,
        num_heads=3,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        norm_layer=nn.LayerNorm,
    )
    print(f"Input to V-JEPA-ViT encoder: {input_arr.size()}")
    encoder_out = encoder(input_arr)
    print(f"Output of V-JEPA-ViT encoder: {encoder_out}: ({encoder_out.size()})")

    # Also need to create a prediction head.
    predictor = AttentivePredictor(
        embed_dim=encoder.embed_dim,
        num_heads=encoder.num_heads,
        depth=1,
        num_outputs=2,  # 1 to test a multiheaded case.
    )
    print(
        f"Output of AttentivePredictor head: {predictor(encoder_out)}: ({predictor(encoder_out).size()})"
    )

    # Testing a batched model.
    from torchinfo import summary

    model = nn.Sequential(encoder, predictor)

    batch_size = 4
    summary(model, input_size=(batch_size, 1, 2500, 3, 3), depth=5)

    # Finally, testing the builder function
    # model = built_vit_predictor(
    #     num_pixels=3,
    #     num_frames=2500,
    #     num_outputs=2,
    #     patch_size=3,
    #     patch_tubelet_size=200,
    #     embed_dim=192,  # 192 is the default embedding dimension for Vit-T
    #     num_attn_blocks=12,
    #     attn_blocks_num_attn_heads=3,
    # )

    # summary(model, input_size=(batch_size, 1, 2500, 3, 3), depth=5)

    # # Additional test for larger model based on ViT-B, single output head.
    # model = built_vit_predictor(
    #     num_pixels=3,
    #     num_frames=2500,
    #     num_outputs=1,
    #     patch_size=3,
    #     patch_tubelet_size=200,
    #     embed_dim=768,  # 192 is the default embedding dimension for Vit-T
    #     num_attn_blocks=12,
    #     attn_blocks_num_attn_heads=12,
    # )

    # summary(model, input_size=(batch_size, 1, 2500, 3, 3), depth=5)

    # Additional test for an even smaller model than ViT-Tiny, single output head. Used to define the defaults in the YACS config.
    model = built_vit_predictor(
        num_pixels=3,
        num_frames=2500,
        num_outputs=1,
        patch_size=3,
        patch_tubelet_size=25,
        embed_dim=96,
        num_attn_blocks=6,
        attn_blocks_num_attn_heads=3,
        attn_block_mlp_ratio=2,
    )

    summary(model, input_size=(batch_size, 1, 2500, 3, 3), depth=5)

    # Testing GlobalAveragePoolingPredictor
    model = built_vit_predictor(
        num_pixels=3,
        num_frames=2500,
        num_outputs=1,
        patch_size=3,
        patch_tubelet_size=25,
        embed_dim=96,
        num_attn_blocks=6,
        attn_blocks_num_attn_heads=3,
        attn_block_mlp_ratio=2,
        predictor="global_avg_pool",
    )

    summary(model, input_size=(batch_size, 1, 2500, 3, 3), depth=5)

    # Testing CLS Token
    model = built_vit_predictor(
        num_pixels=3,
        num_frames=2500,
        num_outputs=1,
        patch_size=3,
        patch_tubelet_size=25,
        embed_dim=96,
        num_attn_blocks=6,
        attn_blocks_num_attn_heads=3,
        attn_block_mlp_ratio=2,
        predictor="cls_token",
    )

    summary(model, input_size=(batch_size, 1, 2500, 3, 3), depth=5)
