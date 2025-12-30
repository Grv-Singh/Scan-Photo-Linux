#!/usr/bin/env python3
"""
Automated Photo Scanner and Cropper

This script automates the process of scanning photos using a connected scanner device.
It scans the image, processes it to detect the photo content (ignoring the scanner bed background),
crops it tightly, and saves it as a sequential file.

Features:
- configurable scanner device and resolution
- automatic content detection and cropping
- sequential file naming
"""

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Optional, Tuple

import cv2
import numpy as np


def check_dependencies() -> None:
    """Checks if required system dependencies are installed."""
    if not shutil.which("scanimage"):
        print("Error: 'scanimage' utility not found. Please install SANE (Scanner Access Now Easy).")
        sys.exit(1)


def scan_image(device: str, resolution: int, format_type: str = "pnm") -> str:
    """
    Scans an image using the specified device and settings.

    Returns:
        str: Path to the temporary scanned file.
    """
    print(f"Scanning from device: {device} at {resolution} DPI...")

    # Create a temporary file
    fd, tmp_scan_path = tempfile.mkstemp(suffix=f".{format_type}")
    os.close(fd)  # Close the file descriptor, we just need the path

    try:
        cmd = [
            "scanimage",
            "--device", device,
            "--mode", "Color",
            "--resolution", str(resolution),
            "--format", format_type
        ]

        with open(tmp_scan_path, "wb") as f:
            subprocess.run(cmd, stdout=f, check=True)

        return tmp_scan_path
    except subprocess.CalledProcessError as e:
        if os.path.exists(tmp_scan_path):
            os.remove(tmp_scan_path)
        raise RuntimeError(f"Scanning failed: {e}")
    except Exception as e:
        if os.path.exists(tmp_scan_path):
            os.remove(tmp_scan_path)
        raise e


def get_next_filename(outdir: str, prefix: str = "scan-", extension: str = "png") -> str:
    """Generates the next sequential filename in the output directory."""
    existing = glob.glob(os.path.join(outdir, f"{prefix}*.{extension}"))
    nums = []
    pattern = re.compile(rf"{re.escape(prefix)}(\d+)\.{re.escape(extension)}")

    for f in existing:
        match = pattern.search(os.path.basename(f))
        if match:
            nums.append(int(match.group(1)))

    n = max(nums) + 1 if nums else 1
    return os.path.join(outdir, f"{prefix}{n:03d}.{extension}")


def process_and_crop_image(image_path: str) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Loads, processes, and crops the scanned image to the photo content.

    Returns:
        Tuple[np.ndarray, Tuple[int, int, int, int]]: Cropped image and crop coordinates (x0, y0, x1, y1).
    """
    print("Processing image...")
    img_color = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_color is None:
        raise ValueError("Failed to load scanned image")

    h, w = img_color.shape[:2]

    # Convert to grayscale and blur
    gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edge detection
    edges = cv2.Canny(blur, 50, 150)

    # Dilate to close gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    edges = cv2.dilate(edges, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    ch = 0
    if not contours:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        # Select contour with largest area
        c = max(contours, key=cv2.contourArea)
        x, y, cw, ch = cv2.boundingRect(c)
        x0, y0, x1, y1 = x, y, x+cw, y+ch

    # Refine crop: Find where photo content ends by analyzing intensity changes
    _, high_contrast = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Calculate the average intensity of each row in the detected photo area
    row_intensities = []
    for row in range(y0, y1):
        row_avg = np.mean(high_contrast[row, x0:x1])
        row_intensities.append(row_avg)

    # Find where the intensity changes significantly (photo ends)
    if len(row_intensities) > 10:
        gradient = np.gradient(row_intensities)
        max_drop_idx = np.argmin(gradient)
        if gradient[max_drop_idx] < -10:
            new_bottom = y0 + max_drop_idx
            if new_bottom < y1 and new_bottom > y0 + (y1 - y0) * 0.8:
                y1 = new_bottom

    # Alternative approach: Scan from bottom up
    if y1 >= h - 10:
        content_found = False
        for row in range(h-1, y0, -1):
            non_white_pixels = np.sum(high_contrast[row, x0:x1] < 200)
            total_pixels = x1 - x0
            # Avoid division by zero
            if total_pixels > 0:
                non_white_ratio = non_white_pixels / total_pixels
                if non_white_ratio > 0.1:
                    y1 = min(row + 5, h)
                    content_found = True
                    break

        if not content_found and ch > 0:
             y1 = y + ch

    # Add padding
    pad = 5
    x0 = max(x0 - pad, 0)
    y0 = max(y0 - pad, 0)
    x1 = min(x1 + pad, w)
    y1 = min(y1 + pad, h)

    crop = img_color[y0:y1, x0:x1]
    return crop, (x0, y0, x1, y1)


def main():
    parser = argparse.ArgumentParser(description="Automated Photo Scanner and Cropper")
    parser.add_argument("--device", "-d", type=str, default="hpaio:/usb/HP_LaserJet_M1005?serial=KJ2J7X0",
                        help="Scanner device identifier (use 'scanimage -L' to list)")
    parser.add_argument("--outdir", "-o", type=str, default=".",
                        help="Output directory for scanned images")
    parser.add_argument("--resolution", "-r", type=int, default=300,
                        help="Scan resolution in DPI")
    parser.add_argument("--skip-scan", action="store_true", help="Skip scanning (for testing with existing file)")
    parser.add_argument("--input-file", type=str, help="Input file to process if skipping scan")

    args = parser.parse_args()

    # Ensure output directory exists
    os.makedirs(args.outdir, exist_ok=True)

    tmp_file = None
    try:
        if args.skip_scan:
            if not args.input_file:
                print("Error: --input-file required when using --skip-scan")
                return
            tmp_file = args.input_file
        else:
            check_dependencies()
            tmp_file = scan_image(args.device, args.resolution)

        cropped_img, (x0, y0, x1, y1) = process_and_crop_image(tmp_file)

        outname = get_next_filename(args.outdir)
        cv2.imwrite(outname, cropped_img)

        print(f"Saved tightly cropped COLOR photo as {outname}")
        print(f"Crop coordinates: ({x0}, {y0}) -> ({x1}, {y1})")
        print(f"Crop dimensions: {x1-x0}x{y1-y0} (WxH)")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    finally:
        # Cleanup temp file if we created it
        if not args.skip_scan and tmp_file and os.path.exists(tmp_file):
            os.remove(tmp_file)


if __name__ == "__main__":
    main()
