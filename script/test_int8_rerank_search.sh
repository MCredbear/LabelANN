#!/usr/bin/env bash
# int8 粗排 + fp32 精确复排。
#
# 先用 int8 距离取 R 个候选，再回 fp32 底表重算这 R 个候选的距离、取前 K。
# 相比纯 int8 只多 R 次随机读，换回量化损失的精度，高召回段才站得住。
# ef 会被抬到 max(ef, R)，所以低 ef 档不会出现"池子填不满"的假召回。
#
# 用法：
#   bash script/test_int8_rerank_search.sh
#   RERANK=128 DATASETS="arxiv" bash script/test_int8_rerank_search.sh
#   （R=32 高召回掉点、R=128 白读，实测 64 是折中）
source set.sh

THREADS=${THREADS:-16}
RERANK=${RERANK:-64}
DATASETS=${DATASETS:-"sift laion512 arxiv"}

for data in ${DATASETS}; do
  case $data in
    arxiv) flag="-Q"; suffix="_sq8p" ;;
    *)     flag="-q"; suffix="_sq8"  ;;
  esac

  idx=$(printf "./DATA/%s/%s_elastic_%.2f%s.hnsw" "${data}" "${data}" 0.2 "${suffix}")
  log_file="./results/time-log/${data}/int8-rerank-search.log"
  mkdir -p "$(dirname "${log_file}")"

  if [ ! -f "${idx}" ]; then
    echo "[build] ${data} int8 索引缺失，先建一次：${idx}" | tee -a "${log_file}"
    ./build/test/test_elastic_hnsw_build -d "${data}" -s "./DATA/${data}/" \
        -l 12_labels_zipf -e 0.2 ${flag} 2>&1 | tee -a "${log_file}"
  fi

  echo "=== ${data} int8 粗排 + fp32 复排 R=${RERANK} threads=${THREADS} $(date '+%F %T')" | tee -a "${log_file}"
  ./build/test/test_elastic_hnsw_search -d "${data}" -s "./DATA/${data}/" \
      -l 12_labels_zipf -e 0.2 -t "${THREADS}" -k 10 -R "${RERANK}" ${flag} 2>&1 | tee -a "${log_file}"
done
