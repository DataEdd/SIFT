# I Built SIFT from Scratch in Pure NumPy — Here's How It Works

SIFT (Scale-Invariant Feature Transform) is one of the most important algorithms in computer vision. Published by David Lowe in 2004, it detects distinctive keypoints in images that are invariant to scale, rotation, and partially invariant to illumination and viewpoint changes. It's the foundation behind image stitching, object recognition, 3D reconstruction, and visual search.

OpenCV gives you SIFT in a single function call. I wanted to understand what's actually happening inside, so I built the entire pipeline from scratch — 3,000 lines of pure NumPy/SciPy. No OpenCV dependency. This post walks through each stage of the algorithm and what I learned implementing it.

## The Result

Before diving into the algorithm, here's what the implementation can do. Given a reference image (a single license plate) and a cluttered scene (50+ plates), the system finds the matching plate using only feature descriptors:

![License plate detection](../showcase/plate_detection.png)

The algorithm detected 204 keypoints on the reference plate and 11,049 on the scene, matched them using Lowe's ratio test, then filtered outliers with RANSAC homography estimation — all implemented from scratch in NumPy.

---

## Stage 1: Scale-Space Construction

The core insight of SIFT is that features exist at different scales. A corner on a building looks like a corner whether you're standing 10 meters away or 100 meters away — but the detector needs to find it at both distances.

SIFT builds a **Gaussian pyramid**: the image is progressively blurred with increasing sigma values, then downsampled by half to form the next octave. Each octave contains multiple "scales" at different blur levels.

![Gaussian pyramid](../showcase/gaussian_pyramid.png)

My implementation in `gaussian.py` (270 lines) constructs the pyramid using `scipy.ndimage.gaussian_filter`. The sigma values follow a geometric progression within each octave:

```
sigma(s) = sigma_0 * 2^(s / S)
```

where `S` is the number of scales per octave. The key implementation detail: each successive Gaussian is computed incrementally — you don't blur the original image from scratch each time, you blur the previous level by the *difference* in sigma. This is both mathematically correct (Gaussians are associative under convolution) and significantly faster.

## Stage 2: Difference of Gaussians

Adjacent scales in the Gaussian pyramid are subtracted to produce the **Difference of Gaussians (DoG)** pyramid. This approximates the scale-normalized Laplacian of Gaussian (LoG), which is the theoretically optimal blob detector.

![DoG pyramid](../showcase/dog_pyramid.png)

The DoG images reveal edges and blob-like structures. Bright regions in the DoG (red) indicate features at that particular scale — the "natural size" of the feature. The implementation in `dog.py` is the simplest module (164 lines) — it's literally subtraction — but understanding *why* subtraction approximates the Laplacian requires working through the math:

```
DoG = G(sigma * k) - G(sigma) ≈ (k - 1) * sigma^2 * ∇²G
```

## Stage 3: Keypoint Detection

Extrema in the DoG pyramid (points that are maxima or minima compared to their 26 neighbors — 8 spatial + 9 above + 9 below) become keypoint candidates.

But pixel-level detection is imprecise. SIFT refines each keypoint to sub-pixel accuracy using a 3D Taylor expansion of the DoG function and solving for the interpolated extremum location. This is implemented as a small linear system solve using the Hessian matrix at each candidate point.

Then two filters eliminate bad keypoints:
1. **Contrast threshold**: Low-contrast extrema are unstable and get discarded
2. **Edge threshold**: Poorly-localized edges (high ratio of principal curvatures in the Hessian) are removed. This uses the trace-to-determinant ratio of the 2x2 spatial Hessian — same idea as the Harris corner detector.

`keypoints.py` (425 lines) handles all of this — it's the most complex module because the sub-pixel refinement involves iterative convergence with convergence checks.

## Stage 4: Orientation Assignment

Each keypoint gets a dominant orientation computed from gradient histograms in its local neighborhood. A 36-bin histogram (10 degrees per bin) is built from gradient magnitudes and directions, weighted by a Gaussian window centered on the keypoint.

The peak of this histogram determines the keypoint's orientation. If a secondary peak exceeds 80% of the primary peak, the keypoint is duplicated with the second orientation — this handles ambiguous orientations at corners.

All subsequent computations are done relative to this orientation, making the descriptor **rotation-invariant**.

## Stage 5: Descriptor Generation

The 128-dimensional descriptor is the heart of SIFT's discriminative power. Around each keypoint:

1. Take a 16x16 neighborhood, rotated to align with the keypoint's dominant orientation
2. Divide it into a 4x4 grid of cells (each 4x4 pixels)
3. In each cell, compute an 8-bin orientation histogram of gradient directions, weighted by gradient magnitude and a Gaussian window
4. Concatenate: 4 x 4 x 8 = **128 dimensions**
5. Normalize the vector (L2), clip values above 0.2, re-normalize — this reduces the impact of illumination changes

`descriptors.py` (265 lines) implements the rotated sampling, trilinear interpolation across spatial and orientation bins, and the normalization steps.

## Stage 6: Feature Matching

Given two sets of descriptors, matching finds correspondences using L2 distance. But raw nearest-neighbor matching produces many false positives.

**Lowe's ratio test** is the key insight: for each descriptor, compute the distance to the nearest neighbor and the second-nearest neighbor. If the ratio `d1/d2 < threshold` (typically 0.75), the match is distinctive — the best match is significantly better than the second-best. If the ratio is close to 1.0, the match is ambiguous and discarded.

**Cross-check** adds another filter: a match (A→B) is only kept if B also matches back to A.

In the plate detection demo, this pipeline goes from 11,049 scene keypoints → 44 raw matches → 34 geometrically verified inliers on the correct plate.

## Configuration: One Algorithm, Many Tradeoffs

One thing I wanted to get right was making the implementation configurable rather than hardcoded. Different applications need different parameter tradeoffs:

![Configuration presets comparison](../showcase/config_comparison.png)

- **Real-time** (71 keypoints): Fewer scales, hard cap at 500 keypoints, skip first-octave upscaling
- **Small objects** (817 keypoints): 5 scales per octave, upscale first octave to 2x, lower contrast threshold to catch fine features
- **Noisy images** (92 keypoints): Higher contrast threshold to reject noise-induced extrema, pre-blur with denoise sigma, adaptive thresholding
- **High precision** (289 keypoints): 4 scales per octave, strict edge filtering, lower contrast threshold

The `SIFTConfig` dataclass exposes all parameters with sensible defaults and preset factory methods.

## What I Learned

**The math is beautiful but the engineering is tricky.** The SIFT paper describes the algorithm elegantly, but implementing it reveals dozens of edge cases: what happens at image boundaries during convolution, how to handle octaves where the image becomes too small, numerical stability in the Hessian solve, correctly propagating coordinates across octave/scale transformations.

**Scale-space theory is powerful.** The idea that you can make detections independent of image resolution by searching across scales is fundamental — it appears in many other algorithms (SURF, ORB, blob detection, wavelet analysis).

**128 dimensions is a lot.** Each keypoint produces a 128-float descriptor. With thousands of keypoints per image, matching becomes the bottleneck. Real production systems use approximate nearest neighbor search (KD-trees, locality-sensitive hashing). My implementation uses brute-force L2, which is fine for demonstrations but wouldn't scale to real-time video.

**Lowe's ratio test is genius.** It's a simple idea — reject matches where the best candidate isn't significantly better than the runner-up — but it eliminates the majority of false positives with a single threshold.

## Code

The full implementation is on GitHub: [github.com/DataEdd/SIFT](https://github.com/DataEdd/SIFT)

```
sift/              # 3,029 lines — the full algorithm
tests/             # 1,074 lines — 85 tests
tester/            # 883 lines — sudoku detection application
utils/             # 489 lines — visualization
examples/          # 3 example scripts
```

Dependencies: NumPy + SciPy (core), Pillow (image I/O), matplotlib (visualization).

If you're interested in computer vision fundamentals, I'd recommend implementing SIFT yourself. Reading the paper gives you the "what" — implementing it gives you the "why."
