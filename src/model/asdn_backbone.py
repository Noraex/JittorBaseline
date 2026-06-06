"""
Stage-2 去噪骨干：ASDN pointops U-Net（FeatureExtractionUNet）+ ScaleNet 自适应深度。
"""

from typing import Optional

from .asdn_unet import FeatureExtractionUNet

# 兼容旧 import
DenoiseFeatureNet = FeatureExtractionUNet
