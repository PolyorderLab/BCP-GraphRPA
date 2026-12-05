#!/usr/bin/env python3
"""Compose Figure 3a from six individual label-free topology PNGs with uniform stroke width."""

from __future__ import annotations

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "results/figures/architecture_distributions/individual_topologies/preview"
DEFAULT_OUT = ROOT / "results/figures/architecture_distributions/individual_topologies/composed_a"

ITEMS = [
    ("3blocks_sample_27020_Random_3blocks.png", "(1)", "Linear, 3 blocks"),
    ("3blocks_sample_01839_Random_3blocks.png", "(2)", "Single-junction branched, 3 blocks"),
    ("4blocks_sample_19583_Random_4blocks.png", "(3)", "T-shaped, 4 blocks"),
    ("5blocks_sample_12582_Random_5blocks.png", "(4)", "Multi-junction/comb-like, 5 blocks"),
    ("5blocks_sample_00369_Random_5blocks.png", "(5)", "Linear, 5 blocks"),
    ("5blocks_sample_04529_Random_5blocks.png", "(6)", "Four-arm branched, 5 blocks"),
]

W, H = 4800, 2820
PANEL_W, PANEL_H = 1600, 1260
TOP = 70
CONTENT_W, CONTENT_H = 1350, 820
BLUE, ORANGE = "#1045ff", "#ff7900"
TARGET_LINE_WIDTH = 18


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Resolve a cross-platform sans-serif TrueType font on Windows or Linux."""
    candidates = (
        ["arialbd.ttf", "DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold
        else ["arial.ttf", "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def ink_bbox(image: Image.Image) -> tuple[int, int, int, int] | None:
    """Compute the non-white ink bounding box of an RGB topology image."""
    rgb = image.convert("RGB")
    pixels = rgb.get_flattened_data() if hasattr(rgb, "get_flattened_data") else rgb.getdata()
    mask = Image.new("L", rgb.size)
    mask.putdata([255 if min(pixel) < 245 else 0 for pixel in pixels])
    return mask.getbbox()


def centered_text(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, text_font, fill: str = "#222222") -> None:
    """Draw horizontally centered text at the given anchor coordinate."""
    box = draw.textbbox((0, 0), text, font=text_font)
    text_width = box[2] - box[0]
    draw.text((xy[0] - text_width / 2, xy[1]), text, font=text_font, fill=fill)


def thicken_colored_lines(image: Image.Image, width: int = TARGET_LINE_WIDTH) -> Image.Image:
    """Restroke antialiased blue and orange centerlines at a uniform final stroke width."""
    rgb = image.convert("RGB")
    pixels = rgb.load()
    blue_mask = Image.new("L", rgb.size)
    orange_mask = Image.new("L", rgb.size)
    blue_points = []
    orange_points = []

    for y in range(rgb.height):
        for x in range(rgb.width):
            r, g, b = pixels[x, y]
            if b > 150 and b > r * 1.35 and b > g * 1.25:
                blue_points.append((x, y))
            elif r > 170 and r > g * 1.35 and r > b * 1.8:
                orange_points.append((x, y))

    radius = width // 2
    for mask, points in ((blue_mask, blue_points), (orange_mask, orange_points)):
        mask_draw = ImageDraw.Draw(mask)
        for x, y in points:
            mask_draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
    blue_mask = blue_mask.filter(ImageFilter.GaussianBlur(0.65))
    orange_mask = orange_mask.filter(ImageFilter.GaussianBlur(0.65))
    rgb.paste(BLUE, mask=blue_mask)
    rgb.paste(ORANGE, mask=orange_mask)
    return rgb


def main() -> None:
    """Assemble six individual preview PNGs into a uniform-stroke 2x3 panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel_out = args.output_dir / "redrawn_panels_reference_a_linewidth"
    panel_out.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    svg_images = []

    for index, (filename, panel, _caption) in enumerate(ITEMS):
        col, row = index % 3, index // 3
        px, py = col * PANEL_W, TOP + row * PANEL_H
        source = Image.open(args.source_dir / filename).convert("RGB")
        bbox = ink_bbox(source)
        crop = source.crop(bbox) if bbox else source
        scale = min(CONTENT_W / crop.width, CONTENT_H / crop.height)
        lanczos = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
        display = crop.resize((round(crop.width * scale), round(crop.height * scale)), lanczos)
        display = thicken_colored_lines(display)
        display.save(panel_out / filename, dpi=(600, 600), optimize=True)
        x = px + (PANEL_W - display.width) // 2
        y = py + 105 + (CONTENT_H - display.height) // 2
        canvas.paste(display, (x, y))
        draw.text((px + 55, py + 20), panel, font=load_font(58, bold=True), fill="#222222")

        svg_images.append(
            f'<clipPath id="clip{index}"><rect x="{x}" y="{y}" width="{display.width}" height="{display.height}"/></clipPath>\n'
            f'<image href="redrawn_panels_reference_a_linewidth/{escape(filename)}" x="{x}" y="{y}" '
            f'width="{display.width}" height="{display.height}" clip-path="url(#clip{index})"/>'
        )

    legend_y = 2655
    legend_font = load_font(100)
    for start, (color, label) in zip([1370, 2680], [(BLUE, "A block"), (ORANGE, "B block")]):
        draw.line((start, legend_y, start + 250, legend_y), fill=color, width=24)
        centered_text(draw, (start + 520, legend_y - 75), label, legend_font)

    Image.init()
    png = args.output_dir / "figure2a_existing_images_2x3_reference_a_linewidth_600dpi.png"
    canvas.save(png, dpi=(600, 600), optimize=True)
    canvas.save(args.output_dir / "figure2a_existing_images_2x3_reference_a_linewidth.pdf", resolution=600)

    svg_text = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="8in" height="4.7in" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="white"/>',
        *svg_images,
    ]
    for index, (_, panel, _caption) in enumerate(ITEMS):
        col, row = index % 3, index // 3
        px, py = col * PANEL_W, TOP + row * PANEL_H
        svg_text.append(
            f'<text x="{px + 55}" y="{py + 72}" font-family="Arial, DejaVu Sans" font-size="58" font-weight="bold" fill="#222">{panel}</text>'
        )
    svg_text += [
        f'<line x1="1370" y1="{legend_y}" x2="1620" y2="{legend_y}" stroke="{BLUE}" stroke-width="24" stroke-linecap="round"/>',
        f'<text x="1890" y="{legend_y + 35}" text-anchor="middle" font-family="Arial, DejaVu Sans" font-size="100">A block</text>',
        f'<line x1="2680" y1="{legend_y}" x2="2930" y2="{legend_y}" stroke="{ORANGE}" stroke-width="24" stroke-linecap="round"/>',
        f'<text x="3200" y="{legend_y + 35}" text-anchor="middle" font-family="Arial, DejaVu Sans" font-size="100">B block</text>',
        "</svg>",
    ]
    (args.output_dir / "figure2a_existing_images_2x3_reference_a_linewidth.svg").write_text("\n".join(svg_text), encoding="utf-8")
    print(f"Saved {png}")


if __name__ == "__main__":
    main()
