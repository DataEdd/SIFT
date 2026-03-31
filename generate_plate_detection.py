"""Detect a reference plate in a wall of license plates using SIFT."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sift import SIFT, SIFTConfig

OUTPUT_DIR = "showcase"

ref_path = f"{OUTPUT_DIR}/plateref.jpg"
scene_path = f"{OUTPUT_DIR}/plates.jpg"

print("Loading images...")
ref_img = np.array(Image.open(ref_path))
scene_img = np.array(Image.open(scene_path))
print(f"  Reference: {ref_img.shape}")
print(f"  Scene: {scene_img.shape}")

# Resize scene to workable size, keep ref as-is (it's already small)
def resize_max(img, max_dim=1000):
    h, w = img.shape[:2]
    scale = max_dim / max(h, w)
    if scale < 1:
        new_w, new_h = int(w * scale), int(h * scale)
        return np.array(Image.fromarray(img).resize((new_w, new_h), Image.LANCZOS)), scale
    return img, 1.0

scene_img, scene_scale = resize_max(scene_img, 1400)
ref_img, ref_scale = resize_max(ref_img, 500)
print(f"  Resized ref: {ref_img.shape}")
print(f"  Resized scene: {scene_img.shape}")

# Run SIFT
print("\nRunning SIFT...")
sift = SIFT(SIFTConfig.for_high_precision())

kps_ref, desc_ref = sift.detect_and_compute(ref_img)
kps_scene, desc_scene = sift.detect_and_compute(scene_img)
print(f"  Reference: {len(kps_ref)} keypoints")
print(f"  Scene: {len(kps_scene)} keypoints")

# Match with multiple thresholds
for ratio in [0.7, 0.75, 0.8, 0.85]:
    matches = sift.match(desc_ref, desc_scene, ratio_threshold=ratio, cross_check=True)
    print(f"  ratio={ratio}: {len(matches)} matches")

# Use 0.75 for higher quality matches
matches = sift.match(desc_ref, desc_scene, ratio_threshold=0.75, cross_check=True)
print(f"\nUsing {len(matches)} matches (ratio=0.75)")

# Debug: print where each match lands in the scene
for i, m in enumerate(sorted(matches, key=lambda m: m.distance)):
    kp = kps_scene[m.train_idx]
    print(f"  Match {i}: scene ({kp.x:.0f}, {kp.y:.0f}) dist={m.distance:.2f}")

# --- Draw result ---
h_ref, w_ref = ref_img.shape[:2]
h_scene, w_scene = scene_img.shape[:2]
gap = 30
max_h = max(h_ref, h_scene)

# Canvas: ref on left, scene on right
canvas_w = w_ref + gap + w_scene
canvas = Image.new('RGB', (canvas_w, max_h), (30, 30, 30))
# Center ref vertically
ref_y_offset = (max_h - h_ref) // 2
canvas.paste(Image.fromarray(ref_img), (0, ref_y_offset))
canvas.paste(Image.fromarray(scene_img), (w_ref + gap, 0))
draw = ImageDraw.Draw(canvas)

# Draw "REFERENCE" and "SCENE" labels
try:
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    font_small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
except:
    font = ImageFont.load_default()
    font_small = font

# Color palette
colors = [
    (0, 255, 100), (255, 220, 50), (50, 200, 255), (255, 100, 100),
    (200, 100, 255), (100, 255, 200), (255, 150, 50), (100, 180, 255),
    (255, 180, 180), (180, 255, 100), (255, 100, 200), (100, 255, 255),
]

sorted_matches = sorted(matches, key=lambda m: m.distance)

# First run RANSAC to find inliers, then only draw those
if len(matches) >= 4:
    src_pts = np.array([(kps_ref[m.query_idx].x, kps_ref[m.query_idx].y) for m in sorted_matches])
    dst_pts = np.array([(kps_scene[m.train_idx].x, kps_scene[m.train_idx].y) for m in sorted_matches])

    # RANSAC homography estimation
    from numpy.linalg import svd

    def compute_homography(src, dst):
        """Compute homography from 4+ point correspondences using DLT."""
        n = len(src)
        A = []
        for i in range(n):
            x, y = src[i]
            xp, yp = dst[i]
            A.append([-x, -y, -1, 0, 0, 0, x*xp, y*xp, xp])
            A.append([0, 0, 0, -x, -y, -1, x*yp, y*yp, yp])
        A = np.array(A)
        _, _, Vt = svd(A)
        H = Vt[-1].reshape(3, 3)
        return H / H[2, 2]

    def apply_homography(H, pts):
        """Apply homography to points."""
        ones = np.ones((len(pts), 1))
        pts_h = np.hstack([pts, ones])
        transformed = (H @ pts_h.T).T
        transformed = transformed[:, :2] / transformed[:, 2:3]
        return transformed

    best_inliers = []
    best_H = None
    n_iters = 1000
    threshold = 8.0  # pixels

    rng = np.random.RandomState(42)
    for _ in range(n_iters):
        idx = rng.choice(len(src_pts), 4, replace=False)
        try:
            H = compute_homography(src_pts[idx], dst_pts[idx])
            projected = apply_homography(H, src_pts)
            errors = np.sqrt(np.sum((projected - dst_pts)**2, axis=1))
            inliers = np.where(errors < threshold)[0]
            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_H = H
        except:
            continue

    print(f"  RANSAC: {len(best_inliers)}/{len(sorted_matches)} inliers")

    if best_H is not None and len(best_inliers) >= 4:
        # Refit homography on all inliers
        best_H = compute_homography(src_pts[best_inliers], dst_pts[best_inliers])

        # Project reference plate corners into scene
        ref_corners = np.array([
            [0, 0],
            [w_ref, 0],
            [w_ref, h_ref],
            [0, h_ref],
        ], dtype=float)
        scene_corners = apply_homography(best_H, ref_corners)

        inlier_set = set(best_inliers.tolist())

        # Debug: print inlier locations
        for idx in best_inliers:
            m = sorted_matches[idx]
            kp = kps_scene[m.train_idx]
            print(f"    Inlier {idx}: scene ({kp.x:.0f}, {kp.y:.0f})")

        # Draw outlier matches first (dim red)
        for i, match in enumerate(sorted_matches):
            if i in inlier_set:
                continue
            kp1 = kps_ref[match.query_idx]
            kp2 = kps_scene[match.train_idx]
            x1, y1 = int(kp1.x), int(kp1.y) + ref_y_offset
            x2, y2 = int(kp2.x) + w_ref + gap, int(kp2.y)
            draw.line([(x1, y1), (x2, y2)], fill=(100, 50, 50), width=1)

        # Draw inlier matches (bright colors)
        for i, match in enumerate(sorted_matches):
            if i not in inlier_set:
                continue
            kp1 = kps_ref[match.query_idx]
            kp2 = kps_scene[match.train_idx]
            x1, y1 = int(kp1.x), int(kp1.y) + ref_y_offset
            x2, y2 = int(kp2.x) + w_ref + gap, int(kp2.y)
            color = colors[i % len(colors)]
            draw.line([(x1, y1), (x2, y2)], fill=color, width=3)
            r = 6
            draw.ellipse([x1-r, y1-r, x1+r, y1+r], outline=color, width=3)
            draw.ellipse([x2-r, y2-r, x2+r, y2+r], outline=color, width=3)

        # Draw projected quadrilateral on scene
        offset_x = w_ref + gap
        quad_pts = [(int(x + offset_x), int(y)) for x, y in scene_corners]
        print(f"  Quad corners: {quad_pts}")
        for j in range(4):
            p1 = quad_pts[j]
            p2 = quad_pts[(j + 1) % 4]
            draw.line([p1, p2], fill=(0, 255, 0), width=5)
        print(f"  Drew projected bounding quadrilateral on scene")
    else:
        for i, match in enumerate(sorted_matches):
            kp1 = kps_ref[match.query_idx]
            kp2 = kps_scene[match.train_idx]
            x1, y1 = int(kp1.x), int(kp1.y) + ref_y_offset
            x2, y2 = int(kp2.x) + w_ref + gap, int(kp2.y)
            color = colors[i % len(colors)]
            draw.line([(x1, y1), (x2, y2)], fill=color, width=2)
            r = 4
            draw.ellipse([x1-r, y1-r, x1+r, y1+r], outline=color, width=2)
            draw.ellipse([x2-r, y2-r, x2+r, y2+r], outline=color, width=2)
        print(f"  Not enough inliers for homography, drew all matches")

output_path = f"{OUTPUT_DIR}/plate_detection.png"
canvas.save(output_path, dpi=(150, 150))
print(f"\nSaved: {output_path}")
