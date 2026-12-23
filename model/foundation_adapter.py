"""
3D Foundation Model & Vision-Language Adapter Registry for OW3D-RL.
Provides a unified interface to plug in pretrained 3D Foundation Models alongside
MTU3D's native Mask3D / Query3DVLE / CLIP encoders when running on CUDA GPUs.

Supported adapters:
- mtu3d_clip   : Native repository CLIPTextModelWithProjection (modules/language/clip.py)
- mtu3d_mask3d : Native repository Mask3D / EmbodiedPQ3DInstSeg backbone
- openshape    : OpenShape PointBERT/SparseConv 3D foundation embedding hook
- uni3d        : Uni3D scalable ViT 3D foundation embedding hook
- ulip2        : ULIP-2 multimodal 3D-Image-Text alignment hook
"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class FoundationModelSpec:
    id: str
    name: str
    modality: str
    embed_dim: int
    repo_or_hub: str
    in_local_repo: bool
    description: str


FOUNDATION_REGISTRY: Dict[str, FoundationModelSpec] = {
    "mtu3d_clip": FoundationModelSpec(
        id="mtu3d_clip",
        name="CLIP ViT-L/14 (Text Encoder)",
        modality="Text → Embedding",
        embed_dim=768,
        repo_or_hub="openai/clip-vit-large-patch14",
        in_local_repo=True,
        description="Native MTU3D encoder in modules/language/clip.py for open-vocabulary grounding.",
    ),
    "mtu3d_mask3d": FoundationModelSpec(
        id="mtu3d_mask3d",
        name="MTU3D / Mask3D (Sparse 3D)",
        modality="Point Cloud → Masks",
        embed_dim=256,
        repo_or_hub="bigai/MTU3D",
        in_local_repo=True,
        description="Native embodied 3D instance segmentation backbone in model/embodied_pq3d_instseg.py.",
    ),
    "owlvit_browser": FoundationModelSpec(
        id="owlvit_browser",
        name="OWL-ViT Base Patch32 (Browser)",
        modality="Image + Text → Boxes",
        embed_dim=512,
        repo_or_hub="Xenova/owlvit-base-patch32",
        in_local_repo=True,
        description="Runs live zero-shot open-vocabulary detection in browser over 326+ classes.",
    ),
    "openshape": FoundationModelSpec(
        id="openshape",
        name="OpenShape (3D Foundation)",
        modality="Point Cloud → CLIP",
        embed_dim=1280,
        repo_or_hub="OpenShape/openshape-pointbert-vitg14-rgb",
        in_local_repo=False,
        description="Optional GPU adapter aligning 3D point clouds to OpenCLIP ViT-G/14 space.",
    ),
    "uni3d": FoundationModelSpec(
        id="uni3d",
        name="Uni3D (ViT 3D Foundation)",
        modality="Point Cloud → CLIP",
        embed_dim=1024,
        repo_or_hub="BAAI/Uni3D",
        in_local_repo=False,
        description="Optional scalable 3D ViT foundation model aligned with image-text encoders.",
    ),
    "ulip2": FoundationModelSpec(
        id="ulip2",
        name="ULIP-2 (Tri-Modal 3D)",
        modality="3D + Image + Text",
        embed_dim=512,
        repo_or_hub="Salesforce/ULIP",
        in_local_repo=False,
        description="Optional tri-modal pretraining backbone for zero-shot open-world 3D recognition.",
    ),
}


def list_foundation_adapters() -> List[Dict[str, object]]:
    return [spec.__dict__ for spec in FOUNDATION_REGISTRY.values()]
