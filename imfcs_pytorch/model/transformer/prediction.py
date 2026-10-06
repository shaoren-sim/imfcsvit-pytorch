"""Based on the original V-JEPA downstream classification head. Since the original code does not enforce a classification objective, the same attention-pooling head can be used for other tasks such as regression by modifying the targets and loss function."""

import math

import torch
import torch.nn as nn

from imfcs_pytorch.model.transformer.components.blocks import (
    Block,
    CrossAttention,
    CrossAttentionBlock,
)
from imfcs_pytorch.model.transformer.components.initialization import (
    trunc_normal_,
)


class ClassTokenPredictor(nn.Module):
    def __init__(
        self,
        embed_dim: int = 768,
        num_outputs: int = 1,
    ):
        """Basic CLS token predictor head.

        Based on the ViT implementation from lucidrains: https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/vit.py

        Args:
            embed_dim (int, optional): Embedding dimension. Defaults to 768.
            num_outputs (int, optional): Number of expected outputs. Generally corresponds to the number of classes in classification, or the number of regression targets. Defaults to 1.
        """
        super().__init__()
        self.linear = nn.Linear(embed_dim, num_outputs, bias=True)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # x is in the shape (BATCH_SIZE, TOKENS, EMBEDDING_DIM)
        # Assume that the CLS token is the first token in the sequence.
        return x[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is in the shape (BATCH_SIZE, TOKENS, EMBEDDING_DIM)
        # Assume that the CLS token is the first token in the sequence.
        x = x[:, 0]
        x = self.linear(x)
        return x


class GlobalAveragePoolingPredictor(nn.Module):
    def __init__(
        self,
        embed_dim: int = 768,
        num_outputs: int = 1,
    ):
        """Simple global average pooling head. Designed to be applied directly to the output of a ViT.

        Based on the SimpleViT implementation from lucidrains: https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/simple_vit.py

        Args:
            embed_dim (int, optional): Embedding dimension. Defaults to 768.
            num_outputs (int, optional): Number of expected outputs. Generally corresponds to the number of classes in classification, or the number of regression targets. Defaults to 1.
        """
        super().__init__()
        self.linear = nn.Linear(embed_dim, num_outputs, bias=True)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # x is in the shape (BATCH_SIZE, TOKENS, EMBEDDING_DIM)
        # Assume that the CLS token is the first token in the sequence.
        return x.mean(dim=1).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is in the shape (BATCH_SIZE, TOKENS, EMBEDDING_DIM)
        # Perform global_average_pooling over the tokens dimension.
        x = x.mean(dim=1).squeeze(1)
        x = self.linear(x)
        return x


class DinoBERTHead(nn.Module):
    def __init__(
        self,
        embed_dim: int = 768,
        num_outputs: int = 1,
    ):
        """A concatenation of the CLS token and the average pooled token features.

        Based on the original DINO paper (Section F.2 at https://arxiv.org/pdf/2104.14294) and code implementation (https://github.com/facebookresearch/dino/blob/main/eval_linear.py#L168).

        Args:
            embed_dim (int, optional): Embedding dimension, will be multiplied by 2 internally to reflect the concatenation. Defaults to 768.
            num_outputs (int, optional): Number of expected outputs. Generally corresponds to the number of classes in classification, or the number of regression targets. Defaults to 1.
        """
        super().__init__()
        self.linear = nn.Linear(embed_dim * 2, num_outputs, bias=True)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # x is in the shape (BATCH_SIZE, TOKENS, EMBEDDING_DIM)
        # Assume that the CLS token is the first token in the sequence.
        return torch.cat([x[:, 0], x[:, 1:].mean(dim=1)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is in the shape (BATCH_SIZE, TOKENS, EMBEDDING_DIM)
        # Assume that the CLS token is the first token in the sequence.
        x = self.forward_features(x)
        x = self.linear(x)
        return x


class AttentivePooler(nn.Module):
    def __init__(
        self,
        num_queries: int = 1,
        embed_dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        depth: int = 1,
        norm_layer: nn.Module = nn.LayerNorm,
        init_std: float = 0.02,
        qkv_bias: bool = True,
        complete_block: bool = True,
    ):
        """Attentive pooler block, learning a non-linear pooling strategy over the output of the final transformer layer.

        The default used in the original V-JEPA implementation, also shown to improve other methods when replacing global average pooling.

        Args:
            num_queries (int, optional): Number of queries to consider in attentive pooling. Defaults to 1.
            embed_dim (int, optional): Embedding dimension. Defaults to 768.
            num_heads (int, optional): Number of attention heads. Defaults to 12.
            mlp_ratio (float, optional): MLP expansion ratio. Defaults to 4.0.
            depth (int, optional): Number of cross attention block to use. Defaults to 1.
            norm_layer (nn.Module, optional): Norm layer. Defaults to nn.LayerNorm.
            init_std (float, optional): Initialization standard deviation (initialization is based on a normal distribution). Defaults to 0.02.
            qkv_bias (bool, optional): Whether to use a bias in the Q/K/V linear layer. Defaults to True.
            complete_block (bool, optional): Whethe to initialize a "complete" cross-attention block (True), or to use a simplified cross-attention block (False). Defaults to True.
        """
        super().__init__()
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, embed_dim))

        self.complete_block = complete_block
        if complete_block:
            self.cross_attention_block = CrossAttentionBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                norm_layer=norm_layer,
            )
        else:
            self.cross_attention_block = CrossAttention(
                dim=embed_dim, num_heads=num_heads, qkv_bias=qkv_bias
            )

        self.blocks = None
        if depth > 1:
            self.blocks = nn.ModuleList(
                [
                    Block(
                        dim=embed_dim,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        qk_scale=False,
                        norm_layer=norm_layer,
                    )
                    for i in range(depth - 1)
                ]
            )

        self.init_std = init_std
        trunc_normal_(self.query_tokens, std=self.init_std)
        self.apply(self._init_weights)
        self._rescale_blocks()

    def _rescale_blocks(self):
        """Rescale the weights such that all weights obey the unit variance assumption over the depth."""

        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        if self.complete_block:
            rescale(self.cross_attention_block.xattn.proj.weight.data, 1)
            rescale(self.cross_attention_block.mlp.fc2.weight.data, 1)
        else:
            rescale(self.cross_attention_block.proj.weight.data, 1)
        if self.blocks is not None:
            for layer_id, layer in enumerate(self.blocks, 1):
                rescale(layer.attn.proj.weight.data, layer_id + 1)
                rescale(layer.mlp.fc2.weight.data, layer_id + 1)

    def _init_weights(self, m: torch.Tensor):
        """Initialize layer weights.

        Args:
            m (torch.Tensor): Weight parameter.
        """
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.query_tokens.repeat(x.shape[0], 1, 1)
        q = self.cross_attention_block(q, x)
        if self.blocks is not None:
            for blk in self.blocks:
                q = blk(q)
        return q


class AttentivePredictor(nn.Module):
    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        depth: int = 1,
        norm_layer: nn.Module = nn.LayerNorm,
        init_std: float = 0.02,
        qkv_bias: bool = True,
        num_outputs: int = 1,
        complete_block: bool = True,
    ):
        """Attentive prediction head. Designed to be applied directly to the output of a ViT.

        Args:
            embed_dim (int, optional): Embedding dimension. Defaults to 768.
            num_heads (int, optional): Number of attention heads. Defaults to 12.
            mlp_ratio (float, optional): MLP expansion ratio. Defaults to 4.0.
            depth (int, optional): Number of cross attention blocks to use in the AttentivePooler. Defaults to 1.
            norm_layer (nn.Module, optional): Norm layer. Defaults to nn.LayerNorm.
            init_std (float, optional): Initialization standard deviation (initialization is based on a normal distribution). Defaults to 0.02.
            qkv_bias (bool, optional): Whether to use a bias in the Q/K/V linear layer. Defaults to True.
            num_outputs (int, optional): Number of expected outputs. Generally corresponds to the number of classes in classification, or the number of regression targets. Defaults to 1.
            complete_block (bool, optional): Whethe to initialize a "complete" cross-attention block (True), or to use a simplified cross-attention block (False). Defaults to True.
        """
        super().__init__()
        self.pooler = AttentivePooler(
            num_queries=1,
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            depth=depth,
            norm_layer=norm_layer,
            init_std=init_std,
            qkv_bias=qkv_bias,
            complete_block=complete_block,
        )
        self.linear = nn.Linear(embed_dim, num_outputs, bias=True)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.pooler(x).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pooler(x).squeeze(1)
        x = self.linear(x)
        return x


class AttentivePredictorWithCLS(nn.Module):
    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        depth: int = 1,
        norm_layer: nn.Module = nn.LayerNorm,
        init_std: float = 0.02,
        qkv_bias: bool = True,
        num_outputs: int = 1,
        complete_block: bool = True,
    ):
        """Attentive prediction head with CLS token concatenation.

        This head extracts the CLS token and concatenates it with the output of an
        AttentivePooler applied to the patch tokens, similar to the DINOBERT head.

        Args:
            embed_dim (int, optional): Embedding dimension. Defaults to 768.
            num_heads (int, optional): Number of attention heads. Defaults to 12.
            mlp_ratio (float, optional): MLP expansion ratio. Defaults to 4.0.
            depth (int, optional): Number of cross attention blocks to use in the AttentivePooler. Defaults to 1.
            norm_layer (nn.Module, optional): Norm layer. Defaults to nn.LayerNorm.
            init_std (float, optional): Initialization standard deviation. Defaults to 0.02.
            qkv_bias (bool, optional): Whether to use a bias in the Q/K/V linear layer. Defaults to True.
            num_outputs (int, optional): Number of expected outputs. Defaults to 1.
            complete_block (bool, optional): Whether to use a complete cross-attention block. Defaults to True.
        """
        super().__init__()
        self.pooler = AttentivePooler(
            num_queries=1,
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            depth=depth,
            norm_layer=norm_layer,
            init_std=init_std,
            qkv_bias=qkv_bias,
            complete_block=complete_block,
        )
        self.linear = nn.Linear(embed_dim * 2, num_outputs, bias=True)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        cls_token = x[:, 0]
        pooled_patches = self.pooler(x[:, 1:]).squeeze(1)
        return torch.cat([cls_token, pooled_patches], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        x = self.linear(x)
        return x
