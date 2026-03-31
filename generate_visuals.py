"""Generate presentation visuals for SIFT project showcase."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sift import SIFT, SIFTConfig
from sift.gaussian import build_gaussian_pyramid
from sift.dog import build_dog_pyramid
from utils.visualization import draw_keypoints, draw_matches, plot_scale_space, plot_dog_pyramid
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

OUTPUT_DIR = "showcase"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def create_real_test_scene():
    """Create a realistic test scene with text, shapes, and texture."""
    img = np.ones((400, 500, 3), dtype=np.uint8) * 240  # light gray background
    pil_img = Image.fromarray(img)
    draw = ImageDraw.Draw(pil_img)

    # Draw various distinctive features
    # Large circle
    draw.ellipse([50, 50, 150, 150], fill=(30, 60, 120), outline=(10, 30, 80), width=3)
    # Star pattern
    for angle in range(0, 360, 45):
        rad = np.radians(angle)
        x1, y1 = 350 + 50*np.cos(rad), 100 + 50*np.sin(rad)
        draw.line([(350, 100), (x1, y1)], fill=(180, 40, 40), width=2)
    # Rectangle with pattern
    draw.rectangle([80, 220, 200, 340], fill=(60, 130, 60), outline=(30, 80, 30), width=2)
    # Checkerboard corner
    for i in range(5):
        for j in range(5):
            color = (40, 40, 40) if (i + j) % 2 == 0 else (220, 220, 220)
            draw.rectangle([280 + i*25, 220 + j*25, 305 + i*25, 245 + j*25], fill=color)
    # Small circles cluster
    for x, y in [(220, 80), (240, 65), (260, 90), (230, 110), (250, 75)]:
        draw.ellipse([x-8, y-8, x+8, y+8], fill=(150, 80, 180))
    # Triangle
    draw.polygon([(180, 180), (220, 130), (260, 180)], fill=(200, 150, 50), outline=(150, 100, 20))
    # Add some noise/texture for more keypoints
    img = np.array(pil_img)
    np.random.seed(42)
    noise = np.random.randint(-15, 15, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def apply_transform(image, angle_deg=15, scale=0.85, tx=30, ty=20):
    """Apply rotation + scale + translation to simulate a second viewpoint."""
    pil_img = Image.fromarray(image)
    h, w = image.shape[:2]
    cx, cy = w / 2, h / 2

    # Rotation + scale
    transformed = pil_img.rotate(-angle_deg, resample=Image.BICUBIC, expand=False,
                                  center=(cx, cy))
    new_w, new_h = int(w * scale), int(h * scale)
    transformed = transformed.resize((new_w, new_h), Image.BICUBIC)

    # Paste onto same-size canvas with offset
    canvas = Image.new('RGB', (w, h), (200, 200, 200))
    canvas.paste(transformed, (tx, ty))
    return np.array(canvas)


def generate_hero_image():
    """Generate the hero matching image."""
    print("Generating hero image (feature matching between two views)...")
    img1 = create_real_test_scene()
    img2 = apply_transform(img1, angle_deg=12, scale=0.9, tx=25, ty=15)

    sift = SIFT(SIFTConfig.for_high_precision())
    kps1, desc1 = sift.detect_and_compute(img1)
    kps2, desc2 = sift.detect_and_compute(img2)
    matches = sift.match(desc1, desc2, ratio_threshold=0.75, cross_check=True)

    print(f"  Image 1: {len(kps1)} keypoints")
    print(f"  Image 2: {len(kps2)} keypoints")
    print(f"  Matches: {len(matches)}")

    viz = draw_matches(img1, kps1, img2, kps2, matches, max_matches=40,
                       line_color=(50, 180, 50), keypoint_color=(0, 100, 255))

    Image.fromarray(viz).save(f"{OUTPUT_DIR}/hero_matching.png", dpi=(150, 150))
    print(f"  Saved: {OUTPUT_DIR}/hero_matching.png")
    return img1, kps1


def generate_keypoint_visualization(image, keypoints):
    """Generate keypoint overlay with scale circles and orientation arrows."""
    print("Generating keypoint visualization...")
    viz = draw_keypoints(image, keypoints, color=(0, 200, 0),
                         draw_scale=True, draw_orientation=True)
    Image.fromarray(viz).save(f"{OUTPUT_DIR}/keypoints.png", dpi=(150, 150))
    print(f"  Saved: {OUTPUT_DIR}/keypoints.png ({len(keypoints)} keypoints)")


def generate_scale_space_visualization(image):
    """Generate Gaussian pyramid and DoG pyramid visualizations."""
    print("Generating scale-space visualizations...")
    from sift.preprocessing import to_grayscale, normalize
    gray = normalize(to_grayscale(image))

    config = SIFTConfig(num_octaves=4, scales_per_octave=3)
    gaussian_pyramid, _sigmas = build_gaussian_pyramid(gray, config)
    dog_pyramid = build_dog_pyramid(gaussian_pyramid)

    # Gaussian pyramid
    fig = plt.figure(figsize=(14, 8))
    fig.suptitle("Gaussian Scale Space Pyramid", fontsize=16, fontweight='bold')
    n_octaves = len(gaussian_pyramid)
    n_scales = len(gaussian_pyramid[0])
    for o in range(min(n_octaves, 3)):
        for s in range(min(n_scales, 4)):
            ax = fig.add_subplot(3, 4, o * 4 + s + 1)
            ax.imshow(gaussian_pyramid[o][s], cmap='gray')
            ax.set_title(f"Oct {o}, Scale {s}", fontsize=9)
            ax.axis('off')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/gaussian_pyramid.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR}/gaussian_pyramid.png")

    # DoG pyramid
    fig = plt.figure(figsize=(14, 6))
    fig.suptitle("Difference of Gaussians (DoG) Pyramid", fontsize=16, fontweight='bold')
    for o in range(min(len(dog_pyramid), 3)):
        for s in range(min(len(dog_pyramid[0]), 3)):
            ax = fig.add_subplot(3, 3, o * 3 + s + 1)
            ax.imshow(dog_pyramid[o][s], cmap='RdBu_r')
            ax.set_title(f"Oct {o}, DoG {s}", fontsize=9)
            ax.axis('off')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/dog_pyramid.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR}/dog_pyramid.png")


def generate_sudoku_detection():
    """Run sudoku detection if example images exist."""
    sudoku_path = "tester/sudoku_example_1.jpeg"
    template_path = "tester/empty_sudoku.png"
    if not os.path.exists(sudoku_path) or not os.path.exists(template_path):
        print("Skipping sudoku detection (example images not found)")
        return

    print("Generating sudoku detection visualization...")
    from tester.sudoku_detector import SudokuDetector
    detector = SudokuDetector()
    detector.load_template(template_path)
    result, viz_img = detector.detect_and_draw(sudoku_path, f"{OUTPUT_DIR}/sudoku_detected.png")
    if result and result.found:
        print(f"  Saved: {OUTPUT_DIR}/sudoku_detected.png (confidence: {result.confidence:.2f})")
    else:
        print("  Detection failed or low confidence")


def generate_pipeline_diagram():
    """Generate a clean pipeline overview diagram."""
    print("Generating pipeline diagram...")
    fig, axes = plt.subplots(1, 6, figsize=(18, 3))
    stages = [
        ("1. Input\nImage", "gray"),
        ("2. Gaussian\nPyramid", "#4A90D9"),
        ("3. DoG\nPyramid", "#D94A4A"),
        ("4. Keypoint\nDetection", "#4AD94A"),
        ("5. Orientation\n& Descriptors", "#D9A84A"),
        ("6. Feature\nMatching", "#9B4AD9"),
    ]
    for ax, (label, color) in zip(axes, stages):
        ax.add_patch(plt.Rectangle((0.05, 0.15), 0.9, 0.7,
                                    facecolor=color, alpha=0.3,
                                    edgecolor=color, linewidth=2,
                                    transform=ax.transAxes))
        ax.text(0.5, 0.5, label, ha='center', va='center',
                fontsize=11, fontweight='bold', transform=ax.transAxes)
        ax.axis('off')

    # Add arrows between stages
    for i in range(5):
        fig.text((i + 1) * (1/6) + 0.005, 0.5, "→", fontsize=20, ha='center', va='center',
                 fontweight='bold', color='#333')

    fig.suptitle("SIFT Algorithm Pipeline", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(f"{OUTPUT_DIR}/pipeline.png", dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR}/pipeline.png")


def generate_config_comparison():
    """Compare keypoint counts across different presets."""
    print("Generating config comparison...")
    image = create_real_test_scene()

    configs = {
        "Default": SIFTConfig(),
        "Real-time": SIFTConfig.for_realtime(),
        "Small Objects": SIFTConfig.for_small_objects(),
        "Noisy Images": SIFTConfig.for_noisy_images(),
        "High Precision": SIFTConfig.for_high_precision(),
    }

    results = {}
    for name, config in configs.items():
        sift = SIFT(config)
        kps, descs = sift.detect_and_compute(image)
        results[name] = len(kps)
        print(f"  {name}: {len(kps)} keypoints")

    fig, ax = plt.subplots(figsize=(10, 5))
    names = list(results.keys())
    counts = list(results.values())
    colors = ['#4A90D9', '#4AD94A', '#D9A84A', '#D94A4A', '#9B4AD9']
    bars = ax.bar(names, counts, color=colors, edgecolor='#333', linewidth=0.5)
    ax.set_ylabel("Keypoints Detected", fontsize=12)
    ax.set_title("SIFT Configuration Presets Comparison", fontsize=14, fontweight='bold')
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                str(count), ha='center', va='bottom', fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/config_comparison.png", dpi=150, bbox_inches='tight',
                facecolor='white')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR}/config_comparison.png")


if __name__ == "__main__":
    print("=" * 60)
    print("SIFT Showcase Visual Generator")
    print("=" * 60)

    img, kps = generate_hero_image()
    generate_keypoint_visualization(img, kps)
    generate_scale_space_visualization(img)
    generate_pipeline_diagram()
    generate_config_comparison()
    generate_sudoku_detection()

    print("\n" + "=" * 60)
    print(f"All visuals saved to {OUTPUT_DIR}/")
    print("=" * 60)
