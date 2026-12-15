# PAIR 多轮链路检查

先在激活的 Python 3.11+ 虚拟环境中准备依赖和任务，再按 [双 M5 测试计划](TEST_PLAN.md) 执行预检与验收。

在 benchmark 目录准备 Python 3.11+ 和上游任务。已有 Async-RBench 目录时跳过 clone。

```sh
git clone https://github.com/pope8zdt/Async-RBench.git
git -C Async-RBench checkout 56c25554768a7eeb9b493361f4243ef330dbff8b
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p test_weights.py
```

权重检查在本地 CPU 执行，不下载模型。部署完成后运行 python pair_replay.py --check-only，通过后执行 python pair_replay.py --case data-recovery-service。

在 PAIR 入口机运行，或用 SSH 将 --proxy-port 和 --estimator-port 转发到同一台入口机的 Proxy 和 Estimator。默认端口为 1234 和 8261。先确认 Proxy 已配置 NVPAIR_ESTIMATES_URL，且两台 M5 都已上报目标模型。预检要求两个节点在 5 分钟内上报过模型、Quality 和 Decode 就绪、Proxy 模型列表非空。预检无法证明两节点同时参与了某一轮评分。

脚本读取 task/task.yaml 的 instruction，追加三轮规划问题，保留真实回复，不指定模型。runs 下每行记录一次成功请求的起始时间、端到端耗时、返回模型、响应 ID、token 用量和结束原因。按时间与 PAIR Workload 的 ScheduledOn 核对实际节点。并发时只靠时间无法可靠关联。长任务需检查上下文上限。

这项检查不运行容器工具或官方评分。正式评测见 [上游评分包说明](https://github.com/pope8zdt/Async-RBench/blob/main/docs/judge-bundle.md)。评分包放在仓库外。

## 运行公开任务的主 Agent 和子 Agent

推荐使用 pair_agents.py。它通过上游 load_public_case、_make_start 和 ReferenceScaffold 运行公开工作流。先按照本文开头准备固定版本。在 benchmark 目录执行下列 PowerShell 命令。

```powershell
$env:PYTHONPATH = "Async-RBench/src;.;../services/nvpair-model-router/latency-prediction/prefill"
python pair_agents.py --validate-only
python -m unittest discover -s tests
python pair_agents.py --case data-recovery-service --mode async --steps 3
python pair_agents.py --case data-recovery-service --mode linear --steps 3
```

macOS 下先执行 `export PYTHONPATH=Async-RBench/src:.:../services/nvpair-model-router/latency-prediction/prefill`。--validate-only 只读取公开任务。其余两条运行命令会先预检 PAIR。入口必须使用新版 Proxy 并启用自动选模，Estimator 需连通真实质量服务、Waiting 和 Prefill 接口。主、子 Agent 共用 PAIR 入口，发出的请求省略 model，保留工具定义和历史消息。每个 Agent 默认最多 3 步，每次最多输出 1024 token，默认同时最多 4 个 API 请求。上游框架可能按任务条件提前结束。

本模式只测推理链路。使用本地消息队列直接转发公开子任务结果，禁用文件操作、终端和私有验证，不执行模型生成的命令。工具不可用及步数限制都会影响请求分布。不能将结果当作官方任务成功率。官方 run_episode 需要另行提供 judge bundle。

每次启动通过预检后，在 runs/<时间戳>/ 写入 trace.jsonl 和 summary.json。汇总的 p50_s 和 p95_s 只统计成功 API 请求的完整往返耗时，含排队。episode_s 包含 Agent 处理时间。失败请求单独计数。模型响应 ID 无法直接代表执行节点，未关联到真实 Workload 前不能推断节点分布或 KV 命中率。单元测试使用隔离的 HTTP 替身，输出写入临时目录。



## 两台 M5 自建测试环境

两台机器需在同一 PAIR 信任集群。部署使用独立工作目录，保留原应用和用户的配对设置。命令示例在 PAIR 仓库根目录运行。源码包包含两套 MF 权重。GGUF、DFlash2、Decode 模型及配套文件、ONNX Runtime 和 SSH 凭据需另行准备。

```powershell
New-Item -ItemType Directory -Force benchmark/runs | Out-Null
git archive -o benchmark/runs/services.tar.gz HEAD services
```

复制源码包、mac_pair.sh 和 build_splash.py 到每台 Mac 的空目录。进入该目录，执行 `tar xzf services.tar.gz` 和 `bash mac_pair.sh build`。准备 bin/onnxruntime/ 中的 decode_len.onnx、vocab.txt、metadata.json、libonnxruntime.dylib，并在该目录的上两级，即部署根目录中写入 config.json。以下字节数仅适用本轮校验的同一 GGUF 权重。

```json
{
  "decode_model": "bin/onnxruntime/decode_len.onnx",
  "decode_vocab": "bin/onnxruntime/vocab.txt",
  "decode_metadata": "bin/onnxruntime/metadata.json",
  "decode_library": "bin/onnxruntime/libonnxruntime.dylib",
  "default_slots": 1,
  "models": {"qwen3.8-27b": {"weight_bytes": 16464440224}}
}
```

在每台 Mac 上执行 `bash mac_pair.sh splash`，等待就绪。脚本要求本地已有 Qwen3.8-27B-UD-Q4_K_M.gguf 和 DFlash2 目录。建议测试结束后释放模型。该脚本为避免长时间测试误判驻留状态，关闭了自动空闲释放。

控制机使用仓库自带的 mmlu_edge_joint。首次文本推理需要下载 sentence-transformers/all-MiniLM-L6-v2，离线环境需预先缓存。通过下列命令在独立终端中启动质量服务。真实推理由两台 Mac 完成。

```powershell
$env:PYTHONPATH="services/nvpair-model-router/quality-prediction"
python -m mf_router serve --weights services/nvpair-model-router/quality-prediction/mf_router/weights/mmlu_edge_joint --port 18201
```

分别为入口机和另一台 Mac 开启 SSH 隧道。将 pair-entry、pair-peer 换成本机配置的 SSH 主机别名。端口只绑定回环。将 UUID 替换为 PAIR 的实际节点标识。保持隧道与 Python 服务运行。

```sh
ssh -N -o ExitOnForwardFailure=yes -R 127.0.0.1:18200:127.0.0.1:18201 -R 127.0.0.1:18202:127.0.0.1:18202 -L 127.0.0.1:18305:127.0.0.1:18081 -L 127.0.0.1:18405:127.0.0.1:1234 -L 127.0.0.1:18505:127.0.0.1:8261 pair-entry
ssh -N -o ExitOnForwardFailure=yes -R 127.0.0.1:18200:127.0.0.1:18201 -R 127.0.0.1:18202:127.0.0.1:18202 -L 127.0.0.1:18304:127.0.0.1:18081 -L 127.0.0.1:18404:127.0.0.1:1234 -L 127.0.0.1:18504:127.0.0.1:8261 pair-peer
```

```powershell
$env:PYTHONPATH="services/nvpair-model-router/latency-prediction/prefill"
python benchmark/splash_bridge.py --node ENTRY_UUID=18305 --node PEER_UUID=18304 --origin ENTRY_UUID
```

停止冲突的旧 PAIR Broker 后，两台 Mac 分别执行 `bash mac_pair.sh broker`。从控制机运行以下命令。

```powershell
$env:PYTHONPATH="benchmark/Async-RBench/src;benchmark"
python benchmark/pair_agents.py --proxy-port 18405 --estimator-port 18505 --mode async --steps 2 --concurrency 2 --max-tokens 1024
python benchmark/pair_agents.py --proxy-port 18405 --estimator-port 18505 --mode linear --steps 2 --concurrency 2 --max-tokens 3072
```

### 适用范围

- build_splash.py 在构建时用 Go overlay 替换 LM Studio 引擎清单，让 Proxy 的 1234 入口连接外部已启动的 Splash。清单的两条模型记录可能是同一份权重的两个别名。不要用此构建管理或安装真正的 LM Studio。
- 测试构建中的 scanner 在两台节点最近 15 秒内均成功查询清单时，约每分钟重新发布一次已验证清单。原版本只在清单变化时发布，Estimator 对五分钟未更新的清单会拒绝估算。此调整只在两节点测试构建生效。
- 适配器使用 Splash 的模板、分词和指标接口，复用 M4 Pro 数据表及项目的前缀估计。前缀块长设为 64，缓存估计与实测 cached_tokens 分开解读。重启模型时应重启适配器以清空预测历史。
- 目前只接受确认空闲的队列。忙时、缺失必要计数或观测失败时，适配器拒绝估计该节点。两端同时忙时可能没有可评分节点。多个请求也可能在引擎计数更新前选中同一节点。
- 在入口机 broker.log 检查 proxy request complete 的 id、node_id 和 status。真实选路统计可与两台 Splash 的 splash_requests_submitted_total 增量交叉核对。切换入口节点时须同步切换 origin 和端口。
