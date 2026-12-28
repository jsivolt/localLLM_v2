#!/bin/bash
# Merge range-split model downloads: main file is cut at OFFSET and the tail file appended.
cd /home/sihot/localLLM_v2/models
merge() {
  M=$1; T=$2; O=$3; S=$4; PAT=$5
  while true; do
    ms=$(stat -c%s "$M"); ts=$(stat -c%s "$T" 2>/dev/null || echo 0)
    if [ "$ms" -ge "$O" ]; then
      pkill -f "$PAT" 2>/dev/null
      sleep 1
      truncate -s "$O" "$M"
      while [ "$(stat -c%s "$T")" -lt $((S-O)) ]; do sleep 5; done
      sleep 2
      cat "$T" >> "$M" && rm -f "$T"
      echo "merged $M size=$(stat -c%s "$M") expected=$S"
      return
    fi
    sleep 5
  done
}
merge Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf s1.tail 17500000000 23664328800 "o Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" &
merge Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf s2.tail 6000000000 11520258240 "o Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf" &
wait
echo MERGE_DONE
