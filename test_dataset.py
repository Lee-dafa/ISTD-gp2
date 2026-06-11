import argparse
import sys
from pathlib import Path

from datasets.irstd_dataset import IRSTDDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Test IRSTD dataset loading.")
    parser.add_argument(
        "--root",
        type=str,
        default="dataset",
        help="Dataset root directory. Expected layout: root/images and root/masks.",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Sample index to inspect.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root)

    if not root.exists():
        print(f"Dataset root not found: {root}")
        print("Expected directory layout:")
        print("  dataset/")
        print("    images/")
        print("    masks/")
        print()
        print("You can either create the dataset directory above, or run:")
        print("  python test_dataset.py --root path/to/your/dataset")
        sys.exit(1)

    if not (root / "images").is_dir() or not (root / "masks").is_dir():
        print(f"Invalid dataset layout under: {root}")
        print("Expected subdirectories:")
        print(f"  {root / 'images'}")
        print(f"  {root / 'masks'}")
        sys.exit(1)

    dataset = IRSTDDataset(root_dir=root)

    if args.index < 0 or args.index >= len(dataset):
        print(f"Index out of range: {args.index}. Dataset size: {len(dataset)}")
        sys.exit(1)

    image, mask, filename = dataset[args.index]

    print(f"Dataset size: {len(dataset)}")
    print(f"image.shape: {image.shape}")
    print(f"mask.shape: {mask.shape}")
    print(f"filename: {filename}")


if __name__ == "__main__":
    main()
