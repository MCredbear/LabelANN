#!/usr/bin/env bash
# 纯 int8 底表查询（SQ8）。
#
# 只把底表的数据宽度从 fp32 换成 int8，图结构、倒排表、索引文件都不变：
#   索引文件名带 _sq8（-q 全局 step）或 _sq8p（-Q 逐维 scale）后缀，
#   与 fp32 版本可以共用同一批查询与真值，直接对比 QPS / 召回。
#
#   -q 全局 step：整数取值的数据（SIFT 0–218）无损；归一化嵌入也可用
#   -Q 逐维 scale：长尾分布（Arxiv 4096 维）误差更小
#
# 用法：
#   bash script/test_int8_search.sh
#   DATASETS="arxiv" THREADS=8 bash script/test_int8_search.sh
source set.sh

THREADS=${THREADS:-16}
DATASETS=${DATASETS:-"sift laion512 arxiv"}

for data in ${DATASETS}; do
  case $data in
    arxiv) flag="-Q"; suffix="_sq8p" ;;
    *)     flag="-q"; suffix="_sq8"  ;;
  esac

  idx=$(printf "./DATA/%s/%s_elastic_%.2f%s.hnsw" "${data}" "${data}" 0.2 "${suffix}")
  log_file="./results/time-log/${data}/int8-search.log"
  mkdir -p "$(dirname "${log_file}")"

  if [ ! -f "${idx}" ]; then
    echo "[build] ${data} int8 索引缺失，先建一次：${idx}" | tee -a "${log_file}"
    ./build/test/test_elastic_hnsw_build -d "${data}" -s "./DATA/${data}/" \
        -l 12_labels_zipf -e 0.2 ${flag} 2>&1 | tee -a "${log_file}"
  fi

  echo "=== ${data} 纯 int8 (${flag}) threads=${THREADS} $(date '+%F %T')" | tee -a "${log_file}"
  ./build/test/test_elastic_hnsw_search -d "${data}" -s "./DATA/${data}/" \
      -l 12_labels_zipf -e 0.2 -t "${THREADS}" -k 10 ${flag} 2>&1 | tee -a "${log_file}"
done
