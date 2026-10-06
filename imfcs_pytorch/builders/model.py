import torch
from imfcs_pytorch.model.imfcsnet.imfcsnet import build_imfcsnet
from imfcs_pytorch.model.basic.histogram import build_histogram_of_features
from imfcs_pytorch.model.basic.linreg import build_linear_regression
from imfcs_pytorch.model.transformer.vision_transformer import built_vit_predictor
from imfcs_pytorch.model.transformer.vision_transformer_with_stats_token import (
    build_vit_predictor as build_stats_token_vit_predictor,
)
from imfcs_pytorch.model.transformer.timm_vit import build_timm_vit_predictor

# Typing-specific imports
from torch import nn
from typing import List
from yacs.config import CfgNode


def build_model(cfg: CfgNode, output_list: List[str], device: str) -> nn.Module:
    """Wrapper function that defines the model based on the provided config file. Sends the model to the correct device, and loads pretrained weights if defined under MODEL.WEIGHTS.

    Any new models should be defined in cfg.MODEL, and their definitions should be added in this function, ensuring that interaction of the config file is only limited to the scope of the builder function. This ensures that models cannot arbitrarily change during training or inference.

    Args:
        cfg (CfgNode): YACS config object defining the experiment state.
        output_list (List[str]): List of output names, generally used to initialize the number of output neurons.
        device (str): Device to load model on. Model is sent to the correct device early on, as resuming checkpoints with optimizer states might fail if the model is not on matching device types.

    Returns:
        nn.Module: Built PyTorch model object.
    """
    if cfg.MODEL.NAME.lower() == "imfcsnet":
        model = build_imfcsnet(
            filter_channels=cfg.MODEL.IMFCSNET.FILTER_CHANNELS,
            spatial_agg_block_kernel_size=cfg.MODEL.IMFCSNET.SPATIAL_AGG_BLOCK_KERNEL_SIZE,
            strided_conv_layer_kernel_size=cfg.MODEL.IMFCSNET.STRIDED_CONV_LAYER_KERNEL_SIZE,
            strided_conv_layer_filter_stride=cfg.MODEL.IMFCSNET.STRIDED_CONV_LAYER_FILTER_STRIDE,
            conv1d_group_stages=cfg.MODEL.IMFCSNET.CONV1D_GROUP_STAGES,
            conv1d_group_blocks_per_stage=cfg.MODEL.IMFCSNET.CONV1D_GROUP_BLOCKS_PER_STAGE,
            conv1d_group_filter_size=cfg.MODEL.IMFCSNET.CONV1D_GROUP_FILTER_SIZE,
            dense_mixing_num_stages=cfg.MODEL.IMFCSNET.DENSE_MIXING_NUM_STAGES,
            dense_mixing_blocks_per_stage=cfg.MODEL.IMFCSNET.DENSE_MIXING_BLOCKS_PER_STAGE,
            output_neurons=len(output_list),
            use_original_init=cfg.MODEL.IMFCSNET.USE_ORIGINAL_WEIGHT_INIT,
        )
    elif cfg.MODEL.NAME.lower() == "vit_vanilla":
        model = built_vit_predictor(
            num_pixels=cfg.SIMULATION.CONSTANTS.NUM_PIXELS,
            num_frames=cfg.SIMULATION.CONSTANTS.FRAMES,
            num_outputs=len(output_list),
            patch_size=cfg.MODEL.VISION_TRANSFORMER.PATCHING.PATCH_SIZE,
            patch_tubelet_size=cfg.MODEL.VISION_TRANSFORMER.PATCHING.TUBELET_SIZE,
            embed_dim=cfg.MODEL.VISION_TRANSFORMER.EMBEDDING_DIM,
            num_attn_blocks=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.NUM_BLOCKS,
            attn_blocks_num_attn_heads=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.NUM_ATTENTION_HEADS,
            attn_block_mlp_ratio=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.MLP_EXPANSION_RATIO,
            attn_block_qk_scale=cfg.MODEL.VISION_TRANSFORMER.QK_SCALE,
            attn_block_projection_dropout=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.PROJECTION_DROPOUT,
            attn_block_attention_dropout=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.ATTENTION_DROPOUT,
            norm_layer=cfg.MODEL.VISION_TRANSFORMER.NORM_LAYER,
            in_channels=cfg.MODEL.INPUT_CHANNELS,
            attn_block_qkv_bias=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.USE_QKV_BIAS,
            initialization_stdev=cfg.MODEL.VISION_TRANSFORMER.INITIALIZATION_STDEV,
            pos_embed_uniform_power=cfg.MODEL.VISION_TRANSFORMER.POS_EMBED_UNIFORM_POWER,
            pos_embedding=cfg.MODEL.VISION_TRANSFORMER.POSITIONAL_EMBEDDING,
            predictor=cfg.MODEL.VISION_TRANSFORMER.PREDICTOR,
            num_register_tokens=cfg.MODEL.VISION_TRANSFORMER.NUM_REGISTER_TOKENS,
            use_dilated_patching=False,
            freeze_encoder=cfg.MODEL.VISION_TRANSFORMER.FREEZE_ENCODER,
        )
    elif cfg.MODEL.NAME.lower() == "vit_stats_token":
        model = build_stats_token_vit_predictor(
            num_pixels=cfg.SIMULATION.CONSTANTS.NUM_PIXELS,
            num_frames=cfg.SIMULATION.CONSTANTS.FRAMES,
            num_outputs=len(output_list),
            patch_size=cfg.MODEL.VISION_TRANSFORMER.PATCHING.PATCH_SIZE,
            patch_tubelet_size=cfg.MODEL.VISION_TRANSFORMER.PATCHING.TUBELET_SIZE,
            embed_dim=cfg.MODEL.VISION_TRANSFORMER.EMBEDDING_DIM,
            num_attn_blocks=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.NUM_BLOCKS,
            attn_blocks_num_attn_heads=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.NUM_ATTENTION_HEADS,
            attn_block_mlp_ratio=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.MLP_EXPANSION_RATIO,
            attn_block_qk_scale=cfg.MODEL.VISION_TRANSFORMER.QK_SCALE,
            attn_block_projection_dropout=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.PROJECTION_DROPOUT,
            attn_block_attention_dropout=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.ATTENTION_DROPOUT,
            norm_layer=cfg.MODEL.VISION_TRANSFORMER.NORM_LAYER,
            in_channels=cfg.MODEL.INPUT_CHANNELS,
            attn_block_qkv_bias=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.USE_QKV_BIAS,
            initialization_stdev=cfg.MODEL.VISION_TRANSFORMER.INITIALIZATION_STDEV,
            pos_embed_uniform_power=cfg.MODEL.VISION_TRANSFORMER.POS_EMBED_UNIFORM_POWER,
            pos_embedding=cfg.MODEL.VISION_TRANSFORMER.POSITIONAL_EMBEDDING,
            predictor=cfg.MODEL.VISION_TRANSFORMER.PREDICTOR,
            num_register_tokens=cfg.MODEL.VISION_TRANSFORMER.NUM_REGISTER_TOKENS,
            use_dilated_patching=False,
            freeze_encoder=cfg.MODEL.VISION_TRANSFORMER.FREEZE_ENCODER,
        )
    elif cfg.MODEL.NAME.lower() == "vit_timm_stats_token":
        model = build_timm_vit_predictor(
            num_pixels=cfg.SIMULATION.CONSTANTS.NUM_PIXELS,
            num_frames=cfg.SIMULATION.CONSTANTS.FRAMES,
            num_outputs=len(output_list),
            patch_size=cfg.MODEL.VISION_TRANSFORMER.PATCHING.PATCH_SIZE,
            patch_tubelet_size=cfg.MODEL.VISION_TRANSFORMER.PATCHING.TUBELET_SIZE,
            embed_dim=cfg.MODEL.VISION_TRANSFORMER.EMBEDDING_DIM,
            num_attn_blocks=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.NUM_BLOCKS,
            attn_blocks_num_attn_heads=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.NUM_ATTENTION_HEADS,
            attn_block_mlp_ratio=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.MLP_EXPANSION_RATIO,
            attn_block_projection_dropout=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.PROJECTION_DROPOUT,
            attn_block_attention_dropout=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.ATTENTION_DROPOUT,
            norm_layer=cfg.MODEL.VISION_TRANSFORMER.NORM_LAYER,
            in_channels=cfg.MODEL.INPUT_CHANNELS,
            attn_block_qkv_bias=cfg.MODEL.VISION_TRANSFORMER.ATTENTION_BLOCK.USE_QKV_BIAS,
            predictor=cfg.MODEL.VISION_TRANSFORMER.PREDICTOR,
            num_register_tokens=cfg.MODEL.VISION_TRANSFORMER.NUM_REGISTER_TOKENS,
            freeze_encoder=cfg.MODEL.VISION_TRANSFORMER.FREEZE_ENCODER,
        )
    elif cfg.MODEL.NAME.lower() == "linreg":
        model = build_linear_regression(output_neurons=len(output_list))
    elif cfg.MODEL.NAME.lower() == "histogram":
        model = build_histogram_of_features(
            histogram_bins=cfg.MODEL.HISTOGRAM.BINS, output_neurons=len(output_list)
        )
    else:
        raise ValueError(f"Invalid MODEL.NAME {cfg.MODEL.NAME}.")

    # Send model to device.
    # This needs to happen before loading the state dictionaries.
    # There are some oddities when following the general convention of map_location="cpu".
    # See: https://discuss.pytorch.org/t/loading-a-model-runtimeerror-expected-all-tensors-to-be-on-the-same-device-but-found-at-least-two-devices-cuda-0-and-cpu/143897/9
    model.to(device)

    # After building the model, attempt to load weights if specified.
    if cfg.MODEL.WEIGHTS is not None:
        # Load the checkpoint.
        ckpt = torch.load(cfg.MODEL.WEIGHTS, map_location=device)

        # We assume that the `model_state_dict` key exists in the checkpoint, and that convention should be obeyed.
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        print(f"Loaded model weights from {cfg.MODEL.WEIGHTS}")

    return model
