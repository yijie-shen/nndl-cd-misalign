#!/usr/bin/env python3
"""Pre-compute the cache served by 'cache' mode (prediction masks only, a few MB).

    python demo/build_cache.py --models author bit_seed0 [--images test_1.png ...]
"""
import argparse
import time

import core


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["author", "bit_seed0"])
    parser.add_argument("--images", nargs="*", help="default: the fixed selection of core.list_images()")
    parser.add_argument("--no-ecc", action="store_true")
    args = parser.parse_args()
    started = time.time()
    core.build_cache(args.models, args.images or core.list_images(), ("none",) if args.no_ecc else ("none", "ecc"))
    print(f"done in {time.time() - started:.0f}s, cache {core.cache_size_mb():.1f} MB (limit 300 MB)")


if __name__ == "__main__":
    main()
