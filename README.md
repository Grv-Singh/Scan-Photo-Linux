# Automated Photo Scanner and Cropper

A Python tool designed to automate the digitization of physical photos. It handles scanning via a connected device and intelligently processes the image to detect and crop the photo content, removing the scanner bed background.

## Features

- **Automated Scanning**: Interfaces directly with SANE-compatible scanners.
- **Intelligent Cropping**: Uses computer vision (OpenCV) to detect photo edges and crop out the white background/scanner bed.
- **Sequential Naming**: Automatically saves files with sequential numbering (e.g., `scan-001.png`, `scan-002.png`) to avoid overwrites.
- **Configurable**: Command-line arguments for resolution, output directory, and scanner device.

## Prerequisites

### Hardware
- A scanner supported by SANE (Scanner Access Now Easy).

### Software
- **Python 3.6+**
- **SANE** (`scanimage` utility)
  - Ubuntu/Debian: `sudo apt-get install sane-utils`
  - macOS: `brew install sane-backends`

## Installation

1. Clone this repository.
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the script from the terminal:

```bash
python3 photoscan.py [options]
```

### Options

- `-d`, `--device`: Specify the scanner device (default: `hpaio:/usb/HP_LaserJet_M1005?serial=KJ2J7X0`). Use `scanimage -L` to find your device string.
- `-o`, `--outdir`: Output directory for scanned images (default: current directory).
- `-r`, `--resolution`: Scan resolution in DPI (default: 300).
- `--help`: Show help message.

### Examples

Scan with default settings:
```bash
python3 photoscan.py
```

Scan to a specific directory with higher resolution:
```bash
python3 photoscan.py --outdir ~/Pictures/OldPhotos --resolution 600
```

Specify a different scanner:
```bash
python3 photoscan.py --device "pixma:04A91749_123456"
```

## How it Works

1. **Scanning**: The script calls `scanimage` to capture a full-bed scan to a temporary file.
2. **Processing**:
   - Converts the image to grayscale and applies blurring and edge detection (Canny).
   - Finds the largest contour to estimate the photo's location.
   - **Refinement**: Analyzes row intensities to detect where the photo content actually ends (distinguishing between photo edge and white background).
3. **Saving**: Crops the original color image based on the refined coordinates and saves it as a PNG.

## License

[MIT License](LICENSE)
