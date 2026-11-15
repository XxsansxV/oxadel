"""
OXIF Unified Command-Line Interface (CLI)
Usage:
    oxif encode input.png output.oxy [--quality 80] [--lossless]
    oxif decode input.oxy output.png
    oxif inspect input.oxy
"""

import argparse
import json
import sys
from pathlib import Path
from PIL import Image

import oxif

def encode_cmd(args):
    in_path = Path(args.input)
    out_path = Path(args.output)

    if not in_path.exists():
        print(f"Error: input file '{in_path}' does not exist", file=sys.stderr)
        return 1

    img = Image.open(in_path)
    print(f"Encoding {in_path.name} ({img.width}x{img.height}, {img.mode}) -> {out_path.name}...")

    oxif.save(
        out_path,
        img,
        quality=args.quality,
        lossless=args.lossless,
        max_tile=args.max_tile,
    )

    in_size = in_path.stat().st_size
    out_size = out_path.stat().st_size
    ratio = in_size / out_size if out_size > 0 else 0
    print(f"Done! {in_size:,} bytes -> {out_size:,} bytes ({ratio:.2f}x compression)")
    return 0

def decode_cmd(args):
    in_path = Path(args.input)
    out_path = Path(args.output)

    if not in_path.exists():
        print(f"Error: input file '{in_path}' does not exist", file=sys.stderr)
        return 1

    print(f"Decoding {in_path.name} -> {out_path.name}...")
    decoded = oxif.open(in_path)
    decoded.pil.save(out_path)
    print(f"Done! Saved {decoded.width}x{decoded.height} ({decoded.channels} ch) to {out_path.name}")
    return 0

def inspect_cmd(args):
    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Error: file '{in_path}' does not exist", file=sys.stderr)
        return 1

    with in_path.open("rb") as f:
        data = f.read()

    info = oxif.inspect(data)
    print(json.dumps(info, indent=2))
    return 0

def main():
    parser = argparse.ArgumentParser(description="OXIF (OXygen Image Format) CLI")
    parser.add_argument("--version", action="version", version=f"oxif {oxif.__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Encode
    p_enc = subparsers.add_parser("encode", help="Encode image to .oxy or .oxif")
    p_enc.add_argument("input", help="Source image (PNG, JPEG, etc.)")
    p_enc.add_argument("output", help="Destination (.oxy or .oxif)")
    p_enc.add_argument("-q", "--quality", type=int, default=80, help="Quality 1..100 (default: 80)")
    p_enc.add_argument("-l", "--lossless", action="store_true", help="Exact lossless encoding")
    p_enc.add_argument("--max-tile", type=int, default=256, help="Max quadtree leaf size (default: 256)")
    p_enc.set_defaults(func=encode_cmd)

    # Decode
    p_dec = subparsers.add_parser("decode", help="Decode .oxy or .oxif to PNG/JPEG")
    p_dec.add_argument("input", help="Source .oxy or .oxif")
    p_dec.add_argument("output", help="Destination image (PNG, JPEG, etc.)")
    p_dec.set_defaults(func=decode_cmd)

    # Inspect
    p_ins = subparsers.add_parser("inspect", help="Inspect OXIF header information")
    p_ins.add_argument("input", help="OXIF file to inspect")
    p_ins.set_defaults(func=inspect_cmd)

    args = parser.parse_args()
    return args.func(args)

if __name__ == "__main__":
    sys.exit(main() or 0)
