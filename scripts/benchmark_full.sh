#!/bin/bash
# 完整性能数据采集脚本 - 用于 README 数据更新
# 使用方法: chmod +x benchmark_full.sh && ./benchmark_full.sh

set -e
export LC_ALL=C
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)

# -------------------- 配置 --------------------
CPP_URL="http://localhost:8080/api/inference"
PYTHON_URL="http://localhost:8081/api/inference"
CPP_HEALTH="http://localhost:8080/health"
PYTHON_HEALTH="http://localhost:8081/health"
TEST_IMAGE="${1:-test_dog.jpg}"          # 可传入测试图片路径
REQUESTS=100                             # 延迟统计请求次数
WARMUP=5                                 # 预热请求次数
AB_REQUESTS=1000                         # ab 压测总请求数
AB_CONCURRENCY=4                         # ab 并发数
TIMEOUT=10                               # curl 超时时间

# -------------------- 颜色输出 --------------------
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

info() { echo -e "${GREEN}[INFO]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }

# -------------------- 依赖检查 --------------------
check_command() {
    command -v "$1" >/dev/null 2>&1 || error "$1 未安装，请先安装 (apt install $2)"
}

check_command curl curl
check_command awk gawk
check_command bc bc
check_command ab apache2-utils

check_command python3 python3

# -------------------- 服务健康检查 --------------------
info "检查服务健康状态..."
for url in "$CPP_HEALTH" "$PYTHON_HEALTH"; do
    if ! curl -s -f -o /dev/null --max-time "$TIMEOUT" "$url"; then
        error "服务 $url 不可用，请先启动服务 (docker-compose up -d)"
    fi
done
info "所有服务健康状态正常"

# -------------------- 检查测试图片 --------------------
if [ ! -f "$TEST_IMAGE" ]; then
    warn "测试图片 $TEST_IMAGE 不存在，尝试下载示例图片..."
    wget -q -O test_dog.jpg https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg || error "下载失败，请手动准备测试图片"
    TEST_IMAGE="test_dog.jpg"
fi
info "测试图片: $TEST_IMAGE (大小: $(du -h "$TEST_IMAGE" | cut -f1))"

# 保存原始样本，校验两端输出，通过后才进入吞吐量测试
stamp=$(date +%Y%m%d_%H%M%S)_$$
samples="latency_$stamp.json"
python3 "$SCRIPT_DIR/compare.py" "$TEST_IMAGE" --cpp "$CPP_URL" --python "$PYTHON_URL" \
    --count "$REQUESTS" --warmup "$WARMUP" --timeout "$TIMEOUT" --output "$samples"
stats=$(python3 - "$samples" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    data = json.load(f)["stats"]
for kind in ("inference", "http"):
    for name in ("cpp", "python"):
        for field in ("p50_ms", "p99_ms", "mean_ms"):
            print("%.2f" % data[name][kind][field], end=" ")
PY
)
read -r cpp_p50 cpp_p99 cpp_avg python_p50 python_p99 python_avg c50 c99 cavg p50 p99 pavg <<< "$stats"

# -------------------- 内存占用采集 --------------------
info "采集容器内存占用..."
cpp_mem=$(docker stats --no-stream --format "{{.MemUsage}}" inference-benchmark-cpp-backend-1 2>/dev/null | awk '{print $1}')
python_mem=$(docker stats --no-stream --format "{{.MemUsage}}" inference-benchmark-python-backend-1 2>/dev/null | awk '{print $1}')
[ -z "$cpp_mem" ] && cpp_mem="N/A"
[ -z "$python_mem" ] && python_mem="N/A"
info "C++  内存: $cpp_mem"
info "Python内存: $python_mem"

# -------------------- QPS 吞吐量压测 --------------------
measure_qps() {
    local output
    # 不同预测耗时的 JSON 字节数可能不同，-l 允许可变响应长度。
    output=$(ab -l -s "$TIMEOUT" -n "$AB_REQUESTS" -c "$AB_CONCURRENCY" -p "$TEST_IMAGE" \
        -T 'application/octet-stream' "$1" 2>&1) || { echo "$output" >&2; return 1; }
    printf '%s\n' "$output" > "ab_${2}_$stamp.txt"
    printf '%s\n' "$output" | awk -v expected="$AB_REQUESTS" '
        /^Complete requests:/ {done_count=$3}
        /^Failed requests:/ {failed=$3; found=1}
        /^Non-2xx responses:/ {errors=$3}
        /^Requests per second:/ {qps=$4}
        END {
            if (!found || done_count!=expected || failed!=0 || errors+0!=0 || qps+0<=0) exit 1
            print qps
        }'
}
cpp_qps=$(measure_qps "$CPP_URL" cpp) || error "C++ 压测失败，请检查 ab 日志"
python_qps=$(measure_qps "$PYTHON_URL" python) || error "Python 压测失败，请检查 ab 日志"

info "C++  QPS: $cpp_qps"
info "Python QPS: $python_qps"

# -------------------- 镜像体积 --------------------
info "采集 Docker 镜像体积..."
cpp_size=$(docker images --format "{{.Size}}" inference-benchmark-cpp-backend:latest 2>/dev/null)
python_size=$(docker images --format "{{.Size}}" inference-benchmark-python-backend:latest 2>/dev/null)
[ -z "$cpp_size" ] && cpp_size="N/A"
[ -z "$python_size" ] && python_size="N/A"
info "C++  镜像大小: $cpp_size"
info "Python镜像大小: $python_size"

# -------------------- 环境信息 --------------------
info "采集测试环境信息..."
cpu_model=$(lscpu | grep "Model name" | head -1 | awk -F: '{print $2}' | xargs)
mem_total=$(free -h | grep Mem | awk '{print $2}')
os_version=$(lsb_release -d 2>/dev/null | awk -F: '{print $2}' | xargs || cat /etc/os-release | grep PRETTY_NAME | cut -d '"' -f2)
docker_ver=$(docker --version | awk '{print $3}' | sed 's/,//')

# -------------------- 计算加速比 --------------------
if [ -n "$python_avg" ] && [ -n "$cpp_avg" ] && [ "$(echo "$cpp_avg > 0" | bc)" -eq 1 ]; then
    latency_speedup=$(echo "scale=2; $python_avg / $cpp_avg" | bc)
else
    latency_speedup="N/A"
fi

if [ -n "$cpp_qps" ] && [ -n "$python_qps" ] && [ "$cpp_qps" != "N/A" ] && [ "$python_qps" != "N/A" ] && [ "$(echo "$python_qps > 0" | bc)" -eq 1 ]; then
    qps_speedup=$(echo "scale=2; $cpp_qps / $python_qps" | bc)
else
    qps_speedup="N/A"
fi

# -------------------- 生成报告 --------------------
REPORT_FILE="benchmark_report_$stamp.txt"
{
    echo "=============================================="
    echo "        推理服务性能测试报告"
    echo "=============================================="
    echo "测试时间: $(date)"
    echo "测试图片: $TEST_IMAGE"
    echo "请求次数: $REQUESTS (延迟统计), $AB_REQUESTS (压测)"
    echo ""
    echo "----------------- 环境信息 -----------------"
    echo "CPU:      $cpu_model"
    echo "内存:     $mem_total"
    echo "操作系统: $os_version"
    echo "Docker:   $docker_ver"
    echo ""
    echo "----------------- 模型推理耗时 (毫秒) -----------------"
    echo "C++  : P50: ${cpp_p50} ms, P99: ${cpp_p99} ms, Avg: ${cpp_avg} ms"
    echo "Python: P50: ${python_p50} ms, P99: ${python_p99} ms, Avg: ${python_avg} ms"
    echo ""
    echo "----------------- HTTP 端到端耗时 (毫秒) -----------------"
    echo "C++   P50 $c50  P99 $c99  平均 $cavg"
    echo "Python P50 $p50  P99 $p99  平均 $pavg"
    echo "Top-5 类别顺序和分数容差校验通过，原始样本见 $samples"
    echo "----------------- 内存占用 -----------------"
    echo "C++  : $cpp_mem"
    echo "Python: $python_mem"
    echo ""
    echo "----------------- 吞吐量 (QPS) -----------------"
    echo "C++  : $cpp_qps"
    echo "Python: $python_qps"
    echo ""
    echo "----------------- 镜像体积 -----------------"
    echo "C++  : $cpp_size"
    echo "Python: $python_size"
    echo ""
    echo "加速比 (延迟): ${latency_speedup} x"
    echo "加速比 (QPS) : ${qps_speedup} x"
    echo "=============================================="
} | tee "$REPORT_FILE"

info "报告已保存至: $REPORT_FILE"
