# ResNet18 · 双后端推理对比

[在线体验](https://project.djz.asia/inference/) · [对照测试脚本](scripts/compare.py) · [前端交互测试](scripts/check_ui.py)

上传同一张图，分别调用 C++ / ONNX Runtime 与 Python / PyTorch。先核对 Top‑5 类别、顺序和概率差，再比较模型计算耗时和用户实际等待时间。页面可导出本次结果，单侧失败时可单独重试。

![示例图片在两套推理服务的对照结果](docs/preview.png)

## 请求路径与计时

| 层次 | 实现 | 观察内容 |
| --- | --- | --- |
| [Vue 页面](frontend/src/App.vue) | 同一份图片发送到两个接口 | 本次请求的端到端耗时、分类结果及差异 |
| [Nginx](nginx/nginx.conf) | 同源转发 `/api/cpp/inference` 和 `/api/python/inference` | 分隔两个后端，支持子路径部署 |
| [C++17](cpp-backend/src/inference_engine.cpp) | OpenCV、ONNX Runtime 1.15.1、ResNet18 ONNX | 模型执行耗时 |
| [Python](python-backend/app.py) | OpenCV、PyTorch、ResNet18 ImageNet V1 | 模型执行耗时 |

框架、运行时和 HTTP 服务栈都不同，差异不能单独归因于编程语言。页面的一次测量不代表吞吐量。示例图片在一次联调中得到相同的前五个类别索引 `[258, 270, 261, 259, 257]`，最大概率绝对差约 `1.01 × 10⁻⁶`。这只验证该样本，两端的整体准确率仍需数据集评估。

## 本地运行

使用 Linux x86‑64、Docker 和 Compose v2。C++ 端使用仓库内的 ONNX 模型和 x64 运行库。首次启动 Python 服务时需联网下载 torchvision 权重。构建还依赖 Dockerfile 中配置的镜像源。默认会发布 80、8082、8080 和 8081 端口，请在隔离开发环境中使用。

```bash
docker compose up -d --build
docker compose logs -f python-backend
```

两端就绪后打开 http://127.0.0.1:8082/ ，点击“试用示例”。图片会发送给两套后端，公开演示请使用非敏感图片。结束后运行 `docker compose down`。

## 复现实验

在仓库根目录执行。最后一项需要 Python Playwright 和 Chrome。

```bash
python3 scripts/test_compare.py
g++ -std=c++17 cpp-backend/tests/classification.cpp -o /tmp/test-classification
/tmp/test-classification
python3 scripts/compare.py frontend/public/sample.jpg --warmup 5 --count 100 --output run-01.json
python3 scripts/check_ui.py frontend/public/sample.jpg --url http://127.0.0.1:8082/
```

对照脚本交替请求两个后端，区分模型执行和 HTTP 耗时，报告均值、P50 和 P99。输出文件需使用新文件名。请记录 CPU、线程数和运行环境，再比较不同轮次。[旧版测试记录](scripts/benchmark_report_20260419_115443.txt) 使用早期部署和计时口径，不与当前结果合并。
