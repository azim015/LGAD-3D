#!/usr/bin/env bash
# Extract the nuScenes trainval blobs into the existing dataset tree.
#
# The second drive (/media/arezaei/data1) is owned by another user with mode
# 700 and sudo needs a password, so extraction happens on the main drive.  That
# drive has ~90 GB free against ~254 GB of archives, so each archive is deleted
# as soon as its own extraction exits clean: JPEG barely compresses, so
# extracted size ~ archive size and free space stays roughly flat.
#
# An archive is only ever removed after `tar` returns 0, which checks both the
# gzip CRC and the tar structure.
set -uo pipefail

DL=/home/arezaei/Downloads
ROOT=/home/arezaei/datasets/nuscenes_trainval
LOG=/home/arezaei/Projects/lgad3d/exp/extract.log
MIN_FREE_GB=35          # refuse to start an extraction below this
PARALLEL=3

mkdir -p "$ROOT" "$(dirname "$LOG")"
exec >>"$LOG" 2>&1
say() { echo "[$(date '+%F %T')] $*"; }
free_gb() { df -BG --output=avail "$ROOT" | tail -1 | tr -dc '0-9'; }

say "=== extraction start === free $(free_gb)GB"

# Blobs 01 and 02 were verified already extracted (400/400 spot-checked files
# present on disk), so their archives are redundant.
for b in 01 02; do
  f="$DL/v1.0-trainval${b}_blobs.tgz"
  if [ -f "$f" ]; then
    say "removing redundant $f ($(du -h "$f" | cut -f1)) - already extracted"
    rm -f "$f"
  fi
done
say "free after reclaiming 01/02: $(free_gb)GB"

extract_one() {
  local b=$1
  local f="$DL/v1.0-trainval${b}_blobs.tgz"
  [ -f "$f" ] || { say "blob$b: no archive, skipping"; return 0; }
  if [ ! -s "$f" ]; then
    say "blob$b: archive is EMPTY (0 bytes) - download failed, skipping"
    return 0
  fi
  local sz
  sz=$(du -h "$f" | cut -f1)
  say "blob$b: extracting ($sz)"
  if tar -I pigz -xf "$f" -C "$ROOT"; then
    say "blob$b: extracted OK, removing archive"
    rm -f "$f"
  else
    say "blob$b: EXTRACTION FAILED (tar exit $?) - archive KEPT"
    return 1
  fi
}

running=0
for b in 03 04 05 06 07 08 09 10; do
  while [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; do
    say "only $(free_gb)GB free, waiting for a slot to finish"
    wait -n 2>/dev/null || break
  done
  extract_one "$b" &
  running=$((running + 1))
  if [ "$running" -ge "$PARALLEL" ]; then
    wait -n
    running=$((running - 1))
  fi
done
wait

say "=== extraction done === free $(free_gb)GB"
for d in samples/CAM_FRONT samples/LIDAR_TOP sweeps/CAM_FRONT sweeps/LIDAR_TOP; do
  say "  $d: $(ls "$ROOT/$d" 2>/dev/null | wc -l) files"
done
say "remaining archives: $(ls -la "$DL"/*.tgz 2>/dev/null | wc -l)"
say "EXTRACT_DONE"
