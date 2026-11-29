"""Generate `<domain>_list.txt` label files for Office-31 and Office-Home.

Each output line is `<relative/image/path> <class_index>`, using the class indices
from `<dataset>_categories.yaml` (alphabetically sorted class names), and is written
to `<data_root>/<dataset>/<domain>_list.txt`, the location main.py reads from.

Usage (from the repository root):
    python usefull_files/create_office_lists.py --dataset office-31
    python usefull_files/create_office_lists.py --dataset office-home --data_root datasets
"""
import argparse
import os

import yaml

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# domain name used by the code -> candidate folder names in the raw download
DOMAINS = {
    "office-31": {
        "amazon": ["amazon"],
        "dslr": ["dslr"],
        "webcam": ["webcam"],
    },
    "office-home": {
        "art": ["Art", "art"],
        "clipart": ["Clipart", "clipart"],
        "product": ["Product", "product"],
        "real_world": ["Real World", "Real_World", "RealWorld", "real_world"],
    },
}


def find_domain_dir(dataset_root, candidates):
    for name in candidates:
        path = os.path.join(dataset_root, name)
        if os.path.isdir(path):
            # Office-31 ships as <domain>/images/<class>/...
            images = os.path.join(path, "images")
            return images if os.path.isdir(images) else path
    raise FileNotFoundError(
        f"None of {candidates} found under {dataset_root}. "
        "Check that the dataset is extracted there."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(DOMAINS))
    parser.add_argument("--data_root", default="datasets")
    args = parser.parse_args()

    dataset_root = os.path.join(args.data_root, args.dataset)
    with open(os.path.join(dataset_root, f"{args.dataset}_categories.yaml")) as f:
        class_to_idx = yaml.safe_load(f)

    for domain, candidates in DOMAINS[args.dataset].items():
        domain_dir = find_domain_dir(dataset_root, candidates)
        class_dirs = sorted(
            d for d in os.listdir(domain_dir) if os.path.isdir(os.path.join(domain_dir, d))
        )
        unknown = set(class_dirs) - set(class_to_idx)
        missing = set(class_to_idx) - set(class_dirs)
        if unknown or missing:
            raise ValueError(
                f"{domain}: class folders do not match categories yaml. "
                f"unknown={sorted(unknown)} missing={sorted(missing)}"
            )

        lines = []
        for class_name in class_dirs:
            class_dir = os.path.join(domain_dir, class_name)
            for fname in sorted(os.listdir(class_dir)):
                if fname.lower().endswith(IMG_EXTS):
                    rel = os.path.relpath(os.path.join(class_dir, fname), dataset_root)
                    lines.append(f"{rel.replace(os.sep, '/')} {class_to_idx[class_name]}\n")

        out_file = os.path.join(dataset_root, f"{domain}_list.txt")
        with open(out_file, "w", newline="\n") as f:
            f.writelines(lines)
        print(f"{domain}: {len(lines)} images -> {out_file}")


if __name__ == "__main__":
    main()
