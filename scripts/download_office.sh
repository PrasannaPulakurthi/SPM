#!/usr/bin/env bash
# Download Office-31 and Office-Home into ./datasets, extract them, check the image
# counts against the official numbers, and generate the <domain>_list.txt files.
# Run from the repo root with the spm-env python on PATH:  bash scripts/download_office.sh
set -euo pipefail

ROOT=${1:-datasets}
DL="$ROOT/_downloads"
mkdir -p "$DL" "$ROOT/office-31" "$ROOT/office-home"

# Office-31 (Transfer-Learning-Library mirror; official Google Drive link no longer works)
declare -A O31=(
  [amazon]=https://cloud.tsinghua.edu.cn/f/ec12dfcddade43ab8101/?dl=1
  [dslr]=https://cloud.tsinghua.edu.cn/f/a41d818ae2f34da7bb32/?dl=1
  [webcam]=https://cloud.tsinghua.edu.cn/f/8a41009a166e4131adcd/?dl=1
)
for d in amazon dslr webcam; do
  [ -f "$DL/$d.tgz" ] || curl -L --fail --retry 5 -o "$DL/$d.tgz" "${O31[$d]}"
  tar xzf "$DL/$d.tgz" -C "$ROOT/office-31"
done

# Office-Home (Hugging Face mirror of the official zip)
[ -f "$DL/Office-Home.zip" ] || curl -L --fail --retry 5 -C - -o "$DL/Office-Home.zip" \
  https://huggingface.co/datasets/Kellter/OfficeHomeDataset/resolve/main/Office-Home.zip
unzip -q -o "$DL/Office-Home.zip" -d "$ROOT/office-home"

# Verify image counts against the official releases
check() {  # check <dir> <expected>
  local n; n=$(find "$1" -type f \( -iname '*.jpg' -o -iname '*.png' \) | wc -l)
  if [ "$n" -ne "$2" ]; then echo "MISMATCH $1: $n images (expected $2)"; exit 1; fi
  echo "ok $1: $n"
}
check "$ROOT/office-31/amazon" 2817
check "$ROOT/office-31/dslr" 498
check "$ROOT/office-31/webcam" 795
check "$ROOT/office-home/Art" 2427
check "$ROOT/office-home/Clipart" 4365
check "$ROOT/office-home/Product" 4439
check "$ROOT/office-home/Real_World" 4357

python usefull_files/create_office_lists.py --dataset office-31 --data_root "$ROOT"
python usefull_files/create_office_lists.py --dataset office-home --data_root "$ROOT"
echo "Done. You can delete $DL to save space."
