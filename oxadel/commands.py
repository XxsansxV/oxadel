"""
CLI Commands for Oxadel: encode, decode, inspect
Usage:
    python3 -m oxadel.commands encode input.png output.oxd --quality 85
    python3 -m oxadel.commands decode input.oxd output.png
    python3 -m oxadel.commands inspect input.oxd
"""

import argparse
import sys
from pathlib import Path
from PIL import Image

from .api import decode, encode, inspect

def main():
    parser = argparse.ArgumentParser(description="Oxadel CLI Image Utility")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Encode command
    enc_parser = subparsers.add_parser("encode", help="Encode an image to Oxadel (.oxd)")
    enc_parser.add_argument("input", type=str, help="Path to input image (PNG, JPEG, etc.)")
    enc_parser.add_argument("output", type=str, help="Path to output .oxd or .oxadel file")
    enc_parser.add_argument("--quality", "-q", type=int, default=80, help="Quality 1..100 (default: 80)")
    enc_parser.add_argument("--lossless", "-l", action="store_true", help="100% bit-exact lossless mode")
    enc_parser.add_argument("--max-tile", type=int, default=0, help="Maximum tile dimension (0 = auto: 256 <8MP, 512 >=8MP)")
    enc_parser.add_argument("--anti-rot", "-r", action="store_true", help="Enable Reed-Solomon self-healing parity")
    enc_parser.add_argument("--threads", "-t", type=int, default=0, help="Worker threads (0 = auto)")

    # Decode command
    dec_parser = subparsers.add_parser("decode", help="Decode an Oxadel image")
    dec_parser.add_argument("input", type=str, help="Path to input .oxd file")
    dec_parser.add_argument("output", type=str, help="Path to output image (PNG, PPM, etc.)")
    dec_parser.add_argument("--threads", "-t", type=int, default=0, help="Worker threads (0 = auto)")

    # Inspect command
    ins_parser = subparsers.add_parser("inspect", help="Inspect container header & metadata")
    ins_parser.add_argument("input", type=str, help="Path to Oxadel file")

    args = parser.parse_args()

    if args.command == "encode":
        im = Image.open(args.input)
        data = encode(im, quality=args.quality, lossless=args.lossless,
                      max_tile=args.max_tile, anti_rot=args.anti_rot, threads=args.threads)
        with open(args.output, "wb") as f:
            f.write(data)
        print(f"Encoded {args.input} -> {args.output} ({len(data)} bytes, quality={args.quality}, lossless={args.lossless})")

    elif args.command == "decode":
        with open(args.input, "rb") as f:
            data = f.read()
        ox_img = decode(data, threads=args.threads)
        ox_img.pil.save(args.output)
        repaired_str = " (Repaired via Anti-Rot!)" if ox_img.was_repaired else ""
        print(f"Decoded {args.input} -> {args.output} ({ox_img.width}x{ox_img.height}){repaired_str}")

    elif args.command == "inspect":
        with open(args.input, "rb") as f:
            data = f.read()
        info = inspect(data)
        print("=== Oxadel Container Info ===")
        for k, v in info.items():
            print(f"  {k:15}: {v}")

if __name__ == "__main__":
    main()
