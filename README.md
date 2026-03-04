# EAF Depth

EAF (Electric Arc Furnace) depth estimation using YOLO object detection + monocular depth models.

## Setup

```bash
# Check available Python versions
py --list

# Create virtual environment (use Python 3.11 or 3.12)
py -3.12 -m venv venv

# Activate
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Single Image

```bash
python single_image_inference.py --image path/to/image.jpg --depth
```

With options:

```bash
python single_image_inference.py \
    --image path/to/image.jpg \
    --depth \
    --depth-backend depth_anything \
    --depth-size vitl \
    --depth-mode inverse \
    --conf 0.25
```

### Batch Processing

```bash
python batch_inference.py --folder path/to/image_folder
```

With options:

```bash
python batch_inference.py \
    --folder path/to/image_folder \
    --depth-backend depth_anything \
    --depth-size vitl \
    --depth-mode inverse \
    --conf 0.25
```

### Available Options

| Argument | Choices | Default | Description |
|---|---|---|---|
| `--depth-backend` | `depth_anything`, `midas`, `marigold` | `depth_anything` | Depth model backend |
| `--depth-size` | `vits`, `vitb`, `vitl` (depth_anything) / `large`, `hybrid`, `swin2`, `beit` (midas) | `vitl` | Model size |
| `--depth-mode` | `inverse`, `linear` | `inverse` | Depth scaling formula |
| `--conf` | 0.0 - 1.0 | `0.25` | YOLO confidence threshold |

### Output Structure

```
outputs/<folder>_<backend>_<size>/
├── image_name_1/
│   ├── annotated.jpg
│   ├── depth_map.jpg
│   ├── annotated_with_depth.jpg
│   └── log.txt
├── image_name_2/
│   └── ...
└── batch_summary.txt
```
