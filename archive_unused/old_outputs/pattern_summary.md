# Pattern Analysis — Mean Grad-CAM Maps

N_MEAN=20 images per domain.  Cityscapes: train/aachen.  GTA5: images/

## Quadrant statistics per layer

Mean normalized attention per quadrant (0=none, 1=max).

| Layer | Domain | top-left | top-right | bottom-left | bottom-right | dominant |
|-------|--------|----------|-----------|-------------|--------------|----------|
| layer2 | real | 0.296 | 0.305 | 0.221 | 0.215 | top-right |
| layer2 | synth | 0.239 | 0.226 | 0.220 | 0.237 | top-left |
| layer3 | real | 0.411 | 0.414 | 0.377 | 0.388 | top-right |
| layer3 | synth | 0.306 | 0.166 | 0.179 | 0.122 | top-left |
| layer4 | real | 0.750 | 0.757 | 0.664 | 0.661 | top-right |
| layer4 | synth | 0.681 | 0.597 | 0.323 | 0.360 | top-left |
| multiscale | real | 0.618 | 0.615 | 0.541 | 0.541 | top-left |
| multiscale | synth | 0.693 | 0.577 | 0.377 | 0.387 | top-left |

## Observed patterns

### Real domain (Cityscapes)

Across layers, real-image mean maps tend to show more distributed attention,
with some concentration toward the upper half (roughly where sky and building
tops sit in Cityscapes). The lower road region also receives moderate attention
in layer3, which may reflect texture differences in real asphalt compared to
GTA5's flat-shaded road surface. The attention is generally spread rather than
concentrated in one corner, which is consistent with the model integrating many
texture cues across the scene.

### Synthetic domain (GTA5)

Synthetic-image mean maps show stronger corner activations, particularly
upper-left and upper-right. GTA5 images often have vignetting, lighting
gradients, and rendering artifacts at frame boundaries. The model appears
to use these as discriminative cues. In deeper layers (layer4), this corner
concentration is more pronounced than in layer2 or layer3. The multi-scale
fused map blends the patterns from all three layers.

## Domain pattern table (summary)

| Domain | Main attention pattern | Possible reason | Evidence |
|--------|----------------------|-----------------|----------|
| Real (Cityscapes) | Distributed; upper-half bias | Natural lighting variation; real camera/lens effects | Mean maps, insertion/deletion flat curves |
| Synthetic (GTA5)  | Corner-concentrated (top-L/R) | Rendering vignetting; GTA5 lighting gradients at frame edge | Mean maps, qualitative grid (Step E.3) |

## Uncertainty notes

- Only 20 images from a single city (aachen) for real; patterns may vary across cities.
- Sanity check (Adebayo et al. 2018) confirmed only for layer3. For layer2 and
  multi-scale, it is not yet confirmed that CAMs are model-dependent rather than
  reflecting input structure.
- Language above uses 'may reflect', 'appears to', 'consistent with' intentionally.
  Grad-CAM shows correlation, not causality.
