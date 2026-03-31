# SIFT — Scale-Invariant Feature Transform from Scratch

A complete implementation of David Lowe's SIFT algorithm in pure NumPy/SciPy. No OpenCV. 3,000+ lines covering the full pipeline: Gaussian scale-space construction, Difference of Gaussians, sub-pixel keypoint localization, orientation assignment, 128-dimensional descriptor generation, and feature matching with Lowe's ratio test.

![License plate detected among 50+ plates](showcase/plate_detection.png)
*Finding a single license plate among 50 using only SIFT feature matching and RANSAC homography — all implemented from scratch.*

## Why Build SIFT from Scratch?

OpenCV gives you `cv2.SIFT_create()` in one line. But that teaches you nothing about:

- How scale-space extrema detection actually finds features across scales
- Why the Difference of Gaussians approximates the Laplacian of Gaussian
- How sub-pixel refinement uses Taylor expansion to localize keypoints
- Why 128-dimensional descriptors are rotation-invariant
- How Lowe's ratio test eliminates ambiguous matches

This implementation exposes every step. Every convolution, every gradient computation, every histogram bin — written explicitly in NumPy so you can read, modify, and understand it.

---

## Pipeline

![SIFT pipeline applied to a real image](showcase/pipeline_real.png)

Each stage of the algorithm applied to a real license plate image, from raw input through to feature matching against a cluttered scene.

| Stage | File | Lines | What It Does |
|-------|------|-------|-------------|
| Preprocessing | `sift/preprocessing.py` | 203 | Grayscale conversion, normalization, denoising |
| Gaussian Pyramid | `sift/gaussian.py` | 270 | Multi-octave scale-space with configurable sigma |
| DoG Pyramid | `sift/dog.py` | 164 | Difference of Gaussians for blob detection |
| Keypoint Detection | `sift/keypoints.py` | 425 | Extrema detection, sub-pixel refinement, edge rejection |
| Orientation | `sift/orientation.py` | 330 | Gradient histograms for rotation invariance |
| Descriptors | `sift/descriptors.py` | 265 | 4x4x8 = 128D feature vectors |
| Matching | `sift/matching.py` | 284 | L2 distance, ratio test, cross-check |

---

## How It Works

### Stage 1: Scale-Space Construction

The core insight of SIFT is that real-world features exist at different scales. A corner on a building is still a corner whether photographed from 10m or 100m — but a fixed-scale detector would miss it at the wrong distance. SIFT solves this by searching across a continuous range of scales.

The **scale-space representation** of an image $I(x, y)$ is defined as its convolution with a variable-scale Gaussian:

$$L(x, y, \sigma) = G(x, y, \sigma) * I(x, y)$$

where the Gaussian kernel is:

$$G(x, y, \sigma) = \frac{1}{2\pi\sigma^2} \exp\left(-\frac{x^2 + y^2}{2\sigma^2}\right)$$

This is a foundational result from Lindeberg (1994): the Gaussian is the **only** kernel that doesn't create spurious structures as scale increases — it only suppresses detail, never invents it. Any other smoothing kernel can introduce false edges or extrema that don't exist in the original signal.

SIFT builds a **Gaussian pyramid** by sampling this continuous scale-space at discrete intervals. Within each octave, $S$ scales are sampled at:

$$\sigma_s = \sigma_0 \cdot k^s, \quad k = 2^{1/S}, \quad s = 0, 1, \ldots, S+2$$

The extra scales ($S+2$ instead of $S$) are needed because DoG extrema detection requires neighbors above and below in scale. After each octave, the image is downsampled by 2x (taking every other pixel), and blurring continues — so the next octave covers $2\sigma$ to $4\sigma$, and so on.

![Gaussian Scale-Space Pyramid](showcase/gaussian_pyramid.png)

A key implementation optimization: rather than blurring the original image from scratch at each sigma, we blur incrementally. If we already have $L(x,y,\sigma_s)$ and want $L(x,y,\sigma_{s+1})$, we only need to convolve with a Gaussian of sigma:

$$\sigma_{\text{incremental}} = \sqrt{\sigma_{s+1}^2 - \sigma_s^2}$$

This works because Gaussians are **closed under convolution**: $G(\sigma_1) * G(\sigma_2) = G(\sqrt{\sigma_1^2 + \sigma_2^2})$.

### Stage 2: Difference of Gaussians

The theoretically optimal scale-invariant feature detector is the **scale-normalized Laplacian of Gaussian** (LoG):

$$\sigma^2 \nabla^2 G = \sigma^2 \left(\frac{\partial^2 G}{\partial x^2} + \frac{\partial^2 G}{\partial y^2}\right)$$

The $\sigma^2$ normalization (due to Lindeberg) is necessary for true scale invariance — without it, the Laplacian response decays with scale and larger features are systematically missed.

Computing the LoG directly is expensive (second derivatives + multiple scales). Lowe's key approximation: the **Difference of Gaussians** closely approximates the scale-normalized LoG:

$$D(x, y, \sigma) = L(x, y, k\sigma) - L(x, y, \sigma) \approx (k - 1)\,\sigma^2 \nabla^2 G$$

This follows from the definition of a derivative:

$$\frac{\partial G}{\partial \sigma} = \sigma \nabla^2 G \quad \Longrightarrow \quad G(x,y,k\sigma) - G(x,y,\sigma) \approx (k-1)\sigma \frac{\partial G}{\partial \sigma} = (k-1)\sigma^2 \nabla^2 G$$

The constant factor $(k-1)$ doesn't affect extrema locations, so the DoG finds the same features as the LoG — but the DoG comes for free since we already computed the Gaussian pyramid. No extra convolutions needed, just subtraction.

![Difference of Gaussians Pyramid](showcase/dog_pyramid.png)

### Stage 3: Keypoint Detection and Sub-Pixel Refinement

**Extrema detection**: A point in the DoG pyramid is a keypoint candidate if it is a strict maximum or minimum compared to all **26 neighbors** — 8 in the same scale, 9 in the scale above, and 9 in the scale below.

**Sub-pixel refinement**: Pixel-level localization is imprecise ($\pm 0.5$ pixel error). SIFT refines each candidate using a second-order Taylor expansion of the DoG function $D(\mathbf{x})$ around the candidate location $\mathbf{x}_0 = (x, y, \sigma)$:

$$D(\mathbf{x}_0 + \Delta\mathbf{x}) \approx D(\mathbf{x}_0) + \frac{\partial D}{\partial \mathbf{x}}^T \Delta\mathbf{x} + \frac{1}{2} \Delta\mathbf{x}^T \frac{\partial^2 D}{\partial \mathbf{x}^2} \Delta\mathbf{x}$$

Setting the derivative to zero and solving:

$$\Delta\hat{\mathbf{x}} = -\left(\frac{\partial^2 D}{\partial \mathbf{x}^2}\right)^{-1} \frac{\partial D}{\partial \mathbf{x}}$$

This is a $3 \times 3$ linear system (spatial $x$, spatial $y$, scale $\sigma$). The derivatives are approximated by finite differences on the discrete DoG samples. If $|\Delta\hat{\mathbf{x}}| > 0.5$ in any dimension, the keypoint is re-centered on the neighboring pixel and the process repeats (up to a maximum number of iterations).

The function value at the refined location gives a **contrast score**:

$$D(\hat{\mathbf{x}}) = D(\mathbf{x}_0) + \frac{1}{2} \frac{\partial D}{\partial \mathbf{x}}^T \Delta\hat{\mathbf{x}}$$

Keypoints with $|D(\hat{\mathbf{x}})| < t_c$ (the contrast threshold, typically 0.04) are discarded as low-contrast and unstable.

**Edge rejection**: DoG has strong responses along edges, but these are poorly localized perpendicular to the edge. The principal curvatures of $D$ at a keypoint are proportional to the eigenvalues of the $2 \times 2$ spatial Hessian:

$$\mathbf{H} = \begin{bmatrix} D_{xx} & D_{xy} \\ D_{xy} & D_{yy} \end{bmatrix}$$

Let $\alpha$ and $\beta$ be the eigenvalues with $\alpha \geq \beta$. For an edge, $\alpha \gg \beta$. Rather than computing eigenvalues explicitly, Lowe uses the ratio test:

$$\frac{\text{Tr}(\mathbf{H})^2}{\text{Det}(\mathbf{H})} = \frac{(\alpha + \beta)^2}{\alpha\beta} = \frac{(r+1)^2}{r} \leq \frac{(r_{\text{thresh}}+1)^2}{r_{\text{thresh}}}$$

where $r = \alpha/\beta$. A threshold of $r_{\text{thresh}} = 10$ eliminates keypoints with curvature ratio > 10:1, keeping only well-localized corners and blobs.

### Stage 4: Orientation Assignment

Each keypoint is assigned a **dominant orientation** from its local gradient field, making all subsequent computations rotation-invariant.

For each pixel in a neighborhood around the keypoint (at the keypoint's detected scale), compute the gradient magnitude and direction:

$$m(x, y) = \sqrt{\left(L(x+1, y) - L(x-1, y)\right)^2 + \left(L(x, y+1) - L(x, y-1)\right)^2}$$

$$\theta(x, y) = \arctan\left(\frac{L(x, y+1) - L(x, y-1)}{L(x+1, y) - L(x-1, y)}\right)$$

These gradients are accumulated into a **36-bin orientation histogram** (10 degrees per bin), weighted by magnitude and a Gaussian window of $1.5\sigma_{\text{keypoint}}$:

$$h[\text{bin}(\theta)] \mathrel{+}= m(x,y) \cdot G(x - x_k, y - y_k,\; 1.5\sigma)$$

The dominant orientation is the peak of this histogram (with parabolic interpolation across the 3 bins around the peak for sub-bin accuracy). If any secondary peak exceeds 80% of the maximum, the keypoint is **duplicated** with that second orientation — this handles ambiguous cases like corners where two strong gradient directions exist.

### Stage 5: Descriptor Generation

The 128-dimensional descriptor encodes the local gradient structure around each keypoint in a way that is invariant to rotation and partially invariant to illumination changes.

**Construction**:

1. **Rotate to canonical orientation**: Sample a $16 \times 16$ pixel region around the keypoint, rotated by $-\theta_{\text{dominant}}$ so that the dominant gradient direction always points the same way.

2. **Divide into $4 \times 4$ cells**: Each cell covers $4 \times 4$ pixels.

3. **Gradient histograms per cell**: In each cell, compute an 8-bin orientation histogram (45 degrees per bin) of gradient magnitudes, weighted by a Gaussian window ($\sigma = 8$ pixels, half the descriptor width) to reduce boundary effects.

4. **Trilinear interpolation**: Each gradient sample contributes to neighboring spatial cells and orientation bins proportionally to its distance, preventing hard quantization artifacts.

5. **Concatenate**: $4 \times 4 \times 8 = 128$ values form the raw descriptor.

**Normalization** (critical for illumination invariance):

$$\mathbf{d} \leftarrow \frac{\mathbf{d}}{||\mathbf{d}||_2}, \quad \text{then}\quad d_i \leftarrow \min(d_i, 0.2), \quad \text{then}\quad \mathbf{d} \leftarrow \frac{\mathbf{d}}{||\mathbf{d}||_2}$$

The first L2 normalization handles linear illumination changes (contrast scaling). The clipping at 0.2 reduces the influence of large gradient magnitudes (which can arise from non-linear illumination like specular highlights). The re-normalization after clipping boosts the relative contribution of smaller, more stable gradient features.

### Stage 6: Feature Matching

Given descriptors $\mathbf{d}_i$ from image 1 and $\mathbf{d}_j$ from image 2, the simplest matching finds nearest neighbors by L2 distance:

$$\text{dist}(i, j) = ||\mathbf{d}_i - \mathbf{d}_j||_2$$

But raw nearest-neighbor matching produces many false positives in cluttered scenes. **Lowe's ratio test** addresses this. For a query descriptor $\mathbf{d}_i$, let $\mathbf{d}_{n_1}$ and $\mathbf{d}_{n_2}$ be its nearest and second-nearest neighbors. The match is accepted only if:

$$\frac{||\mathbf{d}_i - \mathbf{d}_{n_1}||}{||\mathbf{d}_i - \mathbf{d}_{n_2}||} < \tau$$

where $\tau$ is typically 0.75. The intuition: if the best match is much closer than the runner-up, the descriptor is **distinctive** — it has a clear single correspondence. If both distances are similar, the descriptor is ambiguous (perhaps a repetitive texture) and should be rejected.

Lowe showed that a ratio threshold of 0.8 eliminates 90% of false matches while discarding only 5% of correct ones.

**Cross-check** adds a symmetry constraint: a match $(i \to j)$ is kept only if $(j \to i)$ also holds — the match must be mutually best.

In the plate detection demo: 11,049 scene keypoints $\to$ 44 ratio-test matches $\to$ 34 RANSAC-verified inliers on the correct plate.

---

## Quick Start

```bash
pip install -e .
```

```python
from sift import SIFT, SIFTConfig
import numpy as np
from PIL import Image

# Load image as numpy array
image = np.array(Image.open("photo.jpg"))

# Detect and compute
sift = SIFT(SIFTConfig.for_high_precision())
keypoints, descriptors = sift.detect_and_compute(image)

# Match between two images
kps1, desc1 = sift.detect_and_compute(image1)
kps2, desc2 = sift.detect_and_compute(image2)
matches = sift.match(desc1, desc2, ratio_threshold=0.75, cross_check=True)
```

## Configuration Presets

![Configuration comparison](showcase/config_comparison.png)

Different tasks need different tradeoffs. The key parameters and how they interact:

| Preset | $S$ (scales/octave) | $\sigma_0$ | Contrast $t_c$ | Edge $r$ | Upscale |
|--------|---------------------|------------|-----------------|-----------|---------|
| Default | 3 | 1.6 | 0.04 | 10 | No |
| Real-time | 2 | 1.6 | 0.04 | 10 | No |
| Small objects | 5 | 1.2 | 0.02 | 10 | Yes (2x) |
| Noisy images | 3 | 1.8 | 0.05 | 10 | No |
| High precision | 4 | 1.6 | 0.02 | 5 | No |

```python
SIFTConfig()                      # Default — balanced (274 keypoints)
SIFTConfig.for_realtime()         # Fewer scales, max 500 kps (71 keypoints)
SIFTConfig.for_small_objects()    # 5 scales/octave, upscale first (817 keypoints)
SIFTConfig.for_noisy_images()     # Higher thresholds, pre-blur (92 keypoints)
SIFTConfig.for_high_precision()   # 4 scales/octave, strict filtering (289 keypoints)
```

Increasing $S$ gives finer scale sampling (more keypoints, slower). Lowering $t_c$ allows weaker features through. Reducing the edge ratio $r$ from 10 to 5 aggressively removes edge-like keypoints, keeping only well-localized blobs and corners. Upscaling the first octave doubles the image before building the pyramid, catching features smaller than 2 pixels.

## Project Structure

```
sift/                  # Core algorithm (3,029 lines)
  config.py            # SIFTConfig, Keypoint, Match dataclasses
  preprocessing.py     # Grayscale, normalize, denoise
  gaussian.py          # Gaussian pyramid construction
  dog.py               # Difference of Gaussians
  keypoints.py         # Extrema detection + sub-pixel refinement
  orientation.py       # Dominant orientation assignment
  descriptors.py       # 128D descriptor computation
  matching.py          # Descriptor matching + ratio test
  template_library.py  # Multi-template matching system
  sift.py              # Main SIFT class (public API)
tests/                 # 85 tests (1,074 lines)
utils/                 # Visualization helpers
tester/                # Sudoku detector application (883 lines)
examples/              # Usage examples
```

## Dependencies

The core algorithm uses only:
- **NumPy** — array operations, linear algebra
- **SciPy** — Gaussian blurring (`ndimage`)

Pillow is used for image I/O (loading/saving files). Matplotlib is used for visualization only. No OpenCV.

## Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

83 passing across preprocessing, Gaussian pyramid construction, DoG computation, keypoint detection, descriptor generation, matching, configuration, and template library.

## Implementation Notes

**Coordinate systems across octaves.** A keypoint detected at pixel $(x, y)$ in octave $o$ corresponds to $(x \cdot 2^o,\; y \cdot 2^o)$ in the original image. But the sub-pixel refinement offset $\Delta\hat{\mathbf{x}}$ is in the local octave's coordinate frame. Getting this wrong shifts every keypoint by a scale-dependent amount — matches still work within a single octave but fail across octaves. The fix is applying the refinement *before* the octave-to-image coordinate transform.

**Incremental blurring precision.** Computing $\sigma_{\text{inc}} = \sqrt{\sigma_{s+1}^2 - \sigma_s^2}$ introduces floating-point error that accumulates across scales. By octave 3, the effective sigma can drift ~2% from the theoretical value. This doesn't break detection but slightly shifts the scale estimate for each keypoint. Tracking cumulative sigma per level (rather than re-deriving from the formula) eliminated the drift.

**Hessian conditioning at low contrast.** The $3\times 3$ Hessian in sub-pixel refinement becomes near-singular in flat image regions where the DoG values are close to zero. NumPy's `linalg.solve` will return a result but $\Delta\hat{\mathbf{x}}$ can be enormous (100+ pixels). The solution: reject any refinement step where $|\Delta\hat{x}| > 0.5$ and re-center, with a hard iteration cap of 5.

**Descriptor boundary sampling.** The 16x16 rotated patch around a keypoint extends outside the image for keypoints near edges. Clamping to image boundaries distorts the descriptor. Discarding these keypoints loses ~15% of detections on typical images. The tradeoff depends on the application — the `SIFTConfig` exposes this as a parameter.

**Brute-force matching scales as $O(n \cdot m)$.** With 11,049 keypoints in the scene and 204 in the reference, that's 2.25M L2 distance computations over 128-dimensional vectors. NumPy broadcasting handles this in ~0.3s, but it wouldn't scale to video. Production systems use KD-trees or locality-sensitive hashing to get $O(n \log m)$. This implementation stays brute-force to keep the code transparent.

## References

- Lowe, D.G. (2004). *Distinctive Image Features from Scale-Invariant Keypoints.* International Journal of Computer Vision, 60(2), 91-110.
- Lindeberg, T. (1994). *Scale-Space Theory in Computer Vision.* Springer.

## License

MIT
