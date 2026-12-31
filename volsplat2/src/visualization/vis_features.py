"""
Feature visualization utilities for projection features.
Inspired by DINOv3 visualization methods.

Includes:
- Spatial Attention visualization
- Cosine Similarity heatmap (DINO-style)
- PCA-based feature visualization
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mpl_colors
from typing import Tuple, Optional, List, Union
import cv2

try:
    from sklearn.decomposition import PCA
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def compute_spatial_attention(
    features: torch.Tensor,
) -> torch.Tensor:
    """
    Compute spatial attention map from features using L2 norm.

    Args:
        features: Feature tensor of shape [B*V, C, H, W]

    Returns:
        attention_map: Spatial attention of shape [B*V, H, W] normalized to [0, 1]
    """
    # Compute L2 norm across channels as attention score
    # [B*V, C, H, W] -> [B*V, H, W]
    attention = torch.norm(features, p=2, dim=1)

    # Normalize to [0, 1] range per image
    b = attention.shape[0]
    attention_flat = attention.view(b, -1)
    attention_min = attention_flat.min(dim=1, keepdim=True)[0].unsqueeze(-1)
    attention_max = attention_flat.max(dim=1, keepdim=True)[0].unsqueeze(-1)
    attention = (attention - attention_min) / (attention_max - attention_min + 1e-8)

    return attention


def compute_cosine_similarity_map(
    features: torch.Tensor,
    query_point: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """
    Compute cosine similarity map between a query point and all other points.
    Uses DINOv3-style L2 normalization along channel dimension.

    Args:
        features: Feature tensor of shape [C, H, W] for single image
        query_point: (h, w) coordinates of query point. If None, uses center.

    Returns:
        similarity_map: Cosine similarity of shape [H, W] in range [-1, 1]
        query_point: The actual query point used
    """
    c, h, w = features.shape

    # Default to center point if not specified
    if query_point is None:
        query_point = (h // 2, w // 2)

    qh, qw = query_point

    # L2 normalize along channel dimension (dim=0 for [C, H, W])
    features_norm = F.normalize(features, p=2, dim=0)  # [C, H, W]

    # Get query feature vector [C]
    query_feat = features_norm[:, qh, qw]  # [C]

    # Compute cosine similarity using einsum (DINO style)
    # query_feat: [C], features_norm: [C, H, W] -> similarity: [H, W]
    similarity = torch.einsum('c, c h w -> h w', query_feat, features_norm)

    return similarity, query_point


def compute_multi_point_similarity(
    features: torch.Tensor,
    query_points: List[Tuple[int, int]],
) -> torch.Tensor:
    """
    Compute cosine similarity maps for multiple query points.

    Args:
        features: Feature tensor of shape [C, H, W]
        query_points: List of (h, w) coordinates

    Returns:
        similarity_maps: Shape [K, H, W] where K is number of query points
    """
    c, h, w = features.shape

    # L2 normalize along channel dimension
    features_norm = F.normalize(features, p=2, dim=0)  # [C, H, W]

    # Get query features [K, C]
    query_feats = torch.stack([features_norm[:, qh, qw] for qh, qw in query_points])

    # Compute similarities using einsum
    # query_feats: [K, C], features_norm: [C, H, W] -> [K, H, W]
    similarities = torch.einsum('k c, c h w -> k h w', query_feats, features_norm)

    return similarities


def apply_colormap(
    values: torch.Tensor,
    colormap: str = "jet",
    vmin: float = -1.0,
    vmax: float = 1.0,
) -> torch.Tensor:
    """
    Apply colormap to values tensor.

    Args:
        values: Tensor of shape [H, W]
        colormap: Matplotlib colormap name
        vmin, vmax: Value range for normalization

    Returns:
        rgb: Tensor of shape [3, H, W] with values in [0, 255]
    """
    if isinstance(values, torch.Tensor):
        values = values.cpu().numpy()

    # Normalize to [0, 1]
    values_norm = np.clip((values - vmin) / (vmax - vmin + 1e-8), 0, 1)

    # Apply colormap
    cmap = cm.get_cmap(colormap)
    colored = cmap(values_norm)[:, :, :3]  # [H, W, 3]

    # Convert to tensor [3, H, W]
    rgb = torch.from_numpy(colored).permute(2, 0, 1).float() * 255

    return rgb


def visualize_similarity_with_marker(
    similarity: torch.Tensor,
    original_image: torch.Tensor,
    query_point: Tuple[int, int],
    colormap: str = "jet",
    alpha: float = 0.6,
    marker_size: int = 10,
) -> torch.Tensor:
    """
    Create similarity heatmap overlaid on original image with query marker.
    Similar to DINO visualization style.

    Args:
        similarity: Similarity map of shape [H, W] with values in [-1, 1]
        original_image: Original RGB image of shape [3, H_orig, W_orig] with values in [0, 1]
        query_point: (h, w) coordinates of query point (in feature space)
        colormap: Matplotlib colormap name
        alpha: Blending factor for overlay
        marker_size: Size of the query point marker

    Returns:
        overlay: RGB visualization of shape [3, H_orig, W_orig] with values in [0, 255]
    """
    h_feat, w_feat = similarity.shape

    if isinstance(similarity, torch.Tensor):
        similarity = similarity.cpu().numpy()
    if isinstance(original_image, torch.Tensor):
        original_image = original_image.cpu().numpy()

    # Normalize similarity from [-1, 1] to [0, 1]
    sim_normalized = (similarity + 1) / 2

    # Apply colormap
    cmap = cm.get_cmap(colormap)
    heatmap = cmap(sim_normalized)[:, :, :3]  # [H, W, 3]

    # Prepare original image [3, H, W] -> [H, W, 3]
    if original_image.shape[0] == 3:
        original_image = np.transpose(original_image, (1, 2, 0))

    h_orig, w_orig = original_image.shape[:2]

    # Resize heatmap to match original image size
    if (h_feat, w_feat) != (h_orig, w_orig):
        heatmap = cv2.resize(heatmap, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)

    # Blend
    overlay = alpha * heatmap + (1 - alpha) * original_image
    overlay = np.clip(overlay, 0, 1)

    # Scale query point to original image coordinates
    scale_h = h_orig / h_feat
    scale_w = w_orig / w_feat
    qh, qw = query_point
    qh_scaled = int(qh * scale_h + scale_h / 2)
    qw_scaled = int(qw * scale_w + scale_w / 2)

    # Draw red cross marker
    overlay_uint8 = (overlay * 255).astype(np.uint8)
    cv2.drawMarker(
        overlay_uint8,
        (qw_scaled, qh_scaled),
        color=(255, 0, 0),  # Red in BGR
        markerType=cv2.MARKER_CROSS,
        markerSize=marker_size,
        thickness=2
    )

    # Convert back to tensor [3, H, W]
    result = torch.from_numpy(overlay_uint8).permute(2, 0, 1).float()

    return result


def compute_pca_visualization(
    features: torch.Tensor,
    n_components: int = 3,
) -> torch.Tensor:
    """
    Compute PCA-based feature visualization (DINO style).
    Projects high-dimensional features to 3D RGB using PCA.

    Args:
        features: Feature tensor of shape [C, H, W]
        n_components: Number of PCA components (should be 3 for RGB)

    Returns:
        pca_rgb: Tensor of shape [3, H, W] with values in [0, 1]
    """
    if not HAS_SKLEARN:
        # Fallback: use channel mean as simple visualization
        c, h, w = features.shape
        # Take first 3 channels or repeat if less
        if c >= 3:
            rgb = features[:3]
        else:
            rgb = features.repeat(3, 1, 1)[:3]
        # Normalize
        rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
        return rgb

    c, h, w = features.shape

    # Reshape to [H*W, C]
    features_flat = features.view(c, -1).permute(1, 0).cpu().numpy()  # [H*W, C]

    # Fit PCA
    pca = PCA(n_components=n_components, whiten=True)
    projected = pca.fit_transform(features_flat)  # [H*W, 3]

    # Reshape back to [H, W, 3]
    projected = torch.from_numpy(projected).view(h, w, 3)

    # Apply sigmoid with scaling for vibrant colors (DINO style)
    projected = torch.sigmoid(projected * 2.0)

    # [H, W, 3] -> [3, H, W]
    return projected.permute(2, 0, 1)


def create_feature_visualization(
    features: torch.Tensor,
    original_images: Optional[torch.Tensor] = None,
    query_points: Optional[List[Tuple[int, int]]] = None,
    num_views: int = 1,
) -> dict:
    """
    Create comprehensive feature visualization including spatial attention,
    cosine similarity maps, and PCA visualization.

    Args:
        features: Feature tensor of shape [B*V, C, H, W]
        original_images: Original RGB images of shape [B*V, 3, H, W] or [B, V, 3, H, W]
        query_points: List of (h, w) query points for similarity. If None, uses centers.
        num_views: Number of views V

    Returns:
        dict with:
            - 'spatial_attention': [B*V, 3, H, W] attention heatmaps
            - 'cosine_similarity': [B*V, 3, H_orig, W_orig] similarity heatmaps with markers
            - 'pca_features': [B*V, 3, H, W] PCA visualization
            - 'query_points': list of actual query points used
    """
    bv, c, h, w = features.shape

    # Reshape original images if needed
    if original_images is not None:
        if original_images.dim() == 5:  # [B, V, 3, H, W]
            original_images = original_images.view(-1, 3, *original_images.shape[-2:])

    # Compute spatial attention
    attention = compute_spatial_attention(features)  # [B*V, H, W]

    # Visualize spatial attention
    attention_viz = []
    for i in range(bv):
        viz = apply_colormap(attention[i], colormap="viridis", vmin=0.0, vmax=1.0)
        attention_viz.append(viz)
    attention_viz = torch.stack(attention_viz, dim=0)  # [B*V, 3, H, W]

    # Compute and visualize cosine similarity
    actual_query_points = []
    similarity_viz = []

    for i in range(bv):
        # Get query point for this image
        if query_points is not None and i < len(query_points):
            qp = query_points[i]
        else:
            qp = None  # Will use center

        # Compute similarity for single image
        sim, actual_qp = compute_cosine_similarity_map(features[i], query_point=qp)
        actual_query_points.append(actual_qp)

        # Create visualization
        if original_images is not None:
            viz = visualize_similarity_with_marker(
                sim,
                original_images[i],
                actual_qp,
                colormap="jet",
                alpha=0.6
            )
        else:
            # Just visualize similarity without overlay
            viz = apply_colormap(sim, colormap="jet", vmin=-1.0, vmax=1.0)

        similarity_viz.append(viz)

    similarity_viz = torch.stack(similarity_viz, dim=0)  # [B*V, 3, H, W]

    # Compute PCA visualization
    pca_viz = []
    for i in range(bv):
        pca_img = compute_pca_visualization(features[i])
        pca_viz.append(pca_img * 255)  # Scale to [0, 255]
    pca_viz = torch.stack(pca_viz, dim=0)  # [B*V, 3, H, W]

    return {
        'spatial_attention': attention_viz,
        'cosine_similarity': similarity_viz,
        'pca_features': pca_viz,
        'query_points': actual_query_points,
    }


def concat_feature_visualizations(
    features: torch.Tensor,
    original_images: torch.Tensor,
    num_views: int,
) -> torch.Tensor:
    """
    Create a concatenated visualization image for logging.

    Layout (for first batch):
    Row 1: Original images (all views)
    Row 2: Spatial attention maps (all views)
    Row 3: Cosine similarity maps with center point marker (all views)
    Row 4: PCA feature visualization (all views)

    Args:
        features: Feature tensor of shape [B*V, C, H, W]
        original_images: Original RGB images [B, V, 3, H, W]
        num_views: Number of views V

    Returns:
        concat_image: [3, H*4, W*V] concatenated visualization (first batch only)
    """
    b = original_images.shape[0]
    v = num_views

    # Get visualizations
    viz_dict = create_feature_visualization(
        features,
        original_images,
        num_views=v
    )

    # Take only first batch
    orig_imgs = original_images[0]  # [V, 3, H, W]
    h_orig, w_orig = orig_imgs.shape[-2:]

    # Get feature resolution
    h_feat, w_feat = viz_dict['spatial_attention'].shape[-2:]

    spatial_attn = viz_dict['spatial_attention'][:v]  # [V, 3, H, W]
    cosine_sim = viz_dict['cosine_similarity'][:v]  # [V, 3, H, W]
    pca_feat = viz_dict['pca_features'][:v]  # [V, 3, H, W]

    # Resize feature visualizations to match original image size
    if (h_feat, w_feat) != (h_orig, w_orig):
        spatial_attn = F.interpolate(
            spatial_attn, size=(h_orig, w_orig), mode='bilinear', align_corners=False
        )
        pca_feat = F.interpolate(
            pca_feat, size=(h_orig, w_orig), mode='bilinear', align_corners=False
        )

    # Cosine similarity might already be at original resolution (from overlay)
    if cosine_sim.shape[-2:] != (h_orig, w_orig):
        cosine_sim = F.interpolate(
            cosine_sim, size=(h_orig, w_orig), mode='bilinear', align_corners=False
        )

    # Prepare original images (scale to [0, 255])
    orig_row = torch.cat([img for img in orig_imgs], dim=-1) * 255  # [3, H, W*V]

    # Concat attention maps
    attn_row = torch.cat([img for img in spatial_attn], dim=-1)  # [3, H, W*V]

    # Concat similarity maps
    sim_row = torch.cat([img for img in cosine_sim], dim=-1)  # [3, H, W*V]

    # Concat PCA visualizations
    pca_row = torch.cat([img for img in pca_feat], dim=-1)  # [3, H, W*V]

    # Stack rows vertically
    concat = torch.cat([
        orig_row.cpu(),
        attn_row.cpu(),
        sim_row.cpu(),
        pca_row.cpu()
    ], dim=1)  # [3, H*4, W*V]

    return concat
