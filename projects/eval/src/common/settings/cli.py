import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["pt", "sft", "alignment"], default="pt")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()