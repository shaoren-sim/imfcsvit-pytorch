"""ViT-specific transformer blocks."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int = None,
        out_features: int = None,
        act_layer: nn.Module = nn.GELU,
        drop: float = 0.0,
    ):
        """Transformer position-wise MLP block.

        Args:
            in_features (int): Input feature dimension size.
            hidden_features (int, optional): Hidden feature dimension size (bottleneck or expansion). Defaults to None, which uses the in_features value.
            out_features (int, optional): Output feature dimension size. Defaults to None, which uses the in_features value.
            act_layer (nn.Module, optional): Activation layer. Defaults to nn.GELU.
            drop (float, optional): Dropout probability. Defaults to 0.0.
        """
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: float = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_sdpa: bool = True,
    ):
        """Attention block.

        Args:
            dim (int): Embedding dimension.
            num_heads (int, optional): Number of attention heads to use. Defaults to 8.
            qkv_bias (bool, optional): Whether to use a bias in the Q/K/V linear layer. Defaults to False.
            qk_scale (float, optional): Scaling factor to apply for QK vector. Defaults to None, which is the sqrt(dim//num_heads).
            attn_drop (float, optional): Attention dropout probability. Defaults to 0.0.
            proj_drop (float, optional): Projection layer dropout probability. Defaults to 0.0.
            use_sdpa (bool, optional): Whether to use the torch.backends.cuda.sdp_kernel scaled-dot-product attention kernel. Defaults to True.
        """
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop_prob = proj_drop
        self.proj_drop = nn.Dropout(proj_drop)
        self.use_sdpa = use_sdpa

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, num_heads, N, D]

        if self.use_sdpa:
            x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.proj_drop_prob if self.training else 0.0)
            attn = None
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, num_heads, D, D]
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: float = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        act_layer: nn.Module = nn.GELU,
        norm_layer: nn.Module = nn.LayerNorm,
    ):
        """Transformer encoder block in ViT-style.

        Args:
            dim (int): Embedding dimension.
            num_heads (int): Number of attention heads in each attention block.
            mlp_ratio (float, optional): MLP expansion factor, giving an MLP dimension of dim * mlp_ratio. Defaults to 4.0.
            qkv_bias (bool, optional): Whether to use a bias in the Q/K/V linear layer. Defaults to False.
            qk_scale (float, optional): Scaling factor to apply for QK vector. Defaults to None, which is the sqrt(dim//num_heads).
            drop (float, optional): Projection dropout probability. Defaults to 0.0.
            attn_drop (float, optional): Attention dropout probability. Defaults to 0.0.
            act_layer (nn.Module, optional): Activation layer for MLP. Defaults to nn.GELU.
            norm_layer (nn.Module, optional): Norm-layer. Defaults to nn.LayerNorm.
        """
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

    def forward(
        self, x: torch.Tensor, return_attention: bool = False, mask: torch.Tensor = None
    ) -> torch.Tensor:
        if return_attention:
            # To return attention, cannot use the fused scaled dot-product attention kernel.
            # https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
            self.attn.use_sdpa = False
            y, attn = self.attn(self.norm1(x), mask=mask)
            x = x + y
            x = x + self.mlp(self.norm2(x))
            return x, attn
        else:
            y, attn = self.attn(self.norm1(x), mask=mask)
            x = x + y
            x = x + self.mlp(self.norm2(x))
            return x


class CrossAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 12,
        qkv_bias: bool = False,
        use_sdpa: bool = True,
    ):
        """Cross-attention layer.

        Args:
            dim (int): Embedding dimension.
            num_heads (int, optional): Number of attention heads. Defaults to 12.
            qkv_bias (bool, optional): Whether to use a bias in the Q/K/V linear layer. Defaults to False.
            use_sdpa (bool, optional): Whether to use the torch.backends.cuda.sdp_kernel scaled-dot-product attention kernel. Defaults to True.
        """
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, int(dim * 2), bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.use_sdpa = use_sdpa

    def forward(self, q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        B, n, C = q.shape
        q = (
            self.q(q)
            .reshape(B, n, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )

        B, N, C = x.shape
        kv = (
            self.kv(x)
            .reshape(B, N, 2, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        k, v = kv[0], kv[1]  # (batch_size, num_heads, seq_len, feature_dim_per_head)

        if self.use_sdpa:
            q = F.scaled_dot_product_attention(q, k, v)
        else:
            xattn = (q @ k.transpose(-2, -1)) * self.scale
            xattn = xattn.softmax(dim=-1)  # (batch_size, num_heads, query_len, seq_len)
            q = xattn @ v

        q = q.transpose(1, 2).reshape(B, n, C)
        q = self.proj(q)

        return q


class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        act_layer: nn.Module = nn.GELU,
        norm_layer: nn.Module = nn.LayerNorm,
    ):
        """Cross-Attention block.

        Args:
            dim (int): Embedding dimension.
            num_heads (int, optional): Number of attention heads to use. Defaults to 8.
            mlp_ratio (float, optional): MLP expansion ratio. Defaults to 4.0.
            qkv_bias (bool, optional): Whether to use a bias in the Q/K/V linear layer. Defaults to False.
            act_layer (nn.Module, optional): Activation layer. Defaults to nn.GELU.
            norm_layer (nn.Module, optional): Norm layer. Defaults to nn.LayerNorm.
        """
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.xattn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(
            in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer
        )

    def forward(self, q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        y = self.xattn(q, self.norm1(x))
        q = q + y
        q = q + self.mlp(self.norm2(q))
        return q
