# ResNet18 · 双后端推理对比

[耗时明细和调优过程](docs/profiling.md) · [在线体验](https://project.djz.asia/inference/) · [对照测试脚本](scripts/compare.py) · [前端交互测试](scripts/check_ui.py)

上传同一张图，分别调用 C++ / ONNX Runtime 与 Python / PyTorch。先核对 Top‑5 类别、顺序和概率差，再比较模型计算耗时和用户实际等待时间。页面可展开处理阶段、导出结果和单独重试失败的后端。点击「试用示例」时，两个服务从本地读取相同的固定样本进行推理，无需浏览器将示例图上传两次。

![示例图片在两套推理服务的对照结果](docs/profile.png)

## 请求路径与计时

| 层次 | 实现 | 观察内容 |
| --- | --- | --- |
| [Vue 页面](frontend/src/App.vue) | 同一份图片发送到两个接口 | 本次请求的端到端耗时、分类结果及差异 |
| [Nginx](nginx/nginx.conf) | 同源转发 `/api/cpp/inference` 和 `/api/python/inference` | 分隔两个后端，支持子路径部署 |
| [C++17](cpp-backend/src/inference_engine.cpp) | OpenCV、ONNX Runtime 1.15.1、ResNet18 ONNX | 模型执行耗时 |
| [Python](python-backend/app.py) | OpenCV、PyTorch、ResNet18 ImageNet V1 | 模型执行耗时 |

框架、运行时和 HTTP 服务栈都不同，差异不能单独归因于编程语言。页面的一次测量不代表吞吐量。示例图片在一次联调中得到相同的前五个类别索引 `[258, 270, 261, 259, 257]`，最大概率绝对差约 `8.94 × 10⁻⁷`。这只验证该样本，两端的整体准确率仍需数据集评估。

## 100 轮推理实验

点击在线页面右上角的“基准报告”可切换模型耗时与本机 HTTP 耗时。[报告截图](docs/profile-report.png) · [100 组逐请求记录](frontend/public/resnet18-100.json)

在同一台 2 vCPU 的 Linux x86‑64 服务器上分别运行 ONNX Runtime 1.15.1 和 PyTorch 2.4.1 CPU。两端 CPU 配额均为 0.8 核。客户端通过回环地址直连后端。固定仓库中的 sample.jpg，串行请求，各预热 5 次，之后交替先后顺序测量 100 对，轮间等待 0.5 秒。单位为毫秒，分位数采用 nearest-rank。

| 计时区间 | 部署 | P50 | P95 | P99 | 均值 |
| --- | --- | ---: | ---: | ---: | ---: |
| 模型前向计算 | C++ / ONNX Runtime | 20.75 | 34.16 | 38.71 | 21.99 |
| 模型前向计算 | Python / PyTorch | 72.63 | 94.83 | 108.87 | 76.28 |
| 本机 HTTP | C++ / ONNX Runtime | 43.02 | 57.13 | 65.17 | 44.78 |
| 本机 HTTP | Python / PyTorch | 120.30 | 151.28 | 215.28 | 124.79 |

100 对请求中两端的 Top‑5 顺序均一致，最大概率绝对差约为 8.94 × 10⁻⁷。脚本分别校验原始分数、归一化概率与类别顺序，任意一对校验失败即停止。100 轮只用了同一张图，不能评估准确率。P99 是第 99 个有序观测值，尾延迟仍需更多轮次验证。

在线报告保存了当次部署的快照。仓库的 Python 构建依赖指定 PyTorch 2.6.0，和当次云端版本不同。下列本地命令复用测试方法，重新生成的结果应单独保存。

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
python3 scripts/check_inputs.py
g++ -std=c++17 cpp-backend/tests/classification.cpp -o /tmp/test-classification
/tmp/test-classification
python3 scripts/compare.py frontend/public/sample.jpg --warmup 5 --count 100 --interval 0.5 --output run-01.json
python3 scripts/check_ui.py frontend/public/sample.jpg --url http://127.0.0.1:8082/
```

对照脚本交替请求两个后端，区分模型执行和 HTTP 耗时，报告均值、P50、P95 和 P99。输出文件需使用新文件名。请记录 CPU、线程数和运行环境，再比较不同轮次。[旧版测试记录](scripts/benchmark_report_20260419_115443.txt) 使用早期部署和计时口径，不与当前结果合并。
