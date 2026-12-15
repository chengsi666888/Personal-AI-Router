# 双 M5 真实 PAIR 路由测试计划

## 给接手 AI 的第一条指令

> 先读本文件和同目录 README.md。默认复用双机部署，先执行第 1 节离线检查和第 2 节在线预检。通过后跑 A1、A2，核对 Proxy 选路和两端 Splash 计数，汇报运行目录、版本、请求成功数、节点分布和限制。要做完整回归再跑 B、C、D。不得直连 Splash 生成回答、指定模型、接入 Mock 或把单元测试输出当成真机结果。遇到阻塞先定位到具体服务与证据。仅在任务授权范围内切换部署。

本计划验证真实多轮推理与选路。使用 Async-RBench 的公开任务和 ReferenceScaffold，主、子 Agent 会调用真实模型。文件操作、命令执行和私有验证均关闭，不计算官方任务得分。达到步数上限只说明本次采样结束。

## 1. 先确认版本和本地环境

以下 PowerShell 命令在同一窗口依次运行。首次接手先确认主仓库、嵌套上游仓库和部署目录都在。首次部署请先按 README 安装依赖并准备上游任务。

```powershell
# 从 PAIR 仓库根目录运行，先激活 Python 虚拟环境
New-Item -ItemType Directory -Force benchmark/runs | Out-Null
$py = (Get-Command python).Source
$env:PYTHONPATH = "benchmark/Async-RBench/src;benchmark;services/nvpair-model-router/latency-prediction/prefill"
git branch --show-current
git rev-parse HEAD
git status --short -- benchmark services
git -C benchmark/Async-RBench rev-parse HEAD
& $py --version
& $py -m unittest discover -s benchmark/tests
if ($LASTEXITCODE) { throw "单元测试失败" }
& $py benchmark/pair_agents.py --case data-recovery-service --mode async --validate-only
if ($LASTEXITCODE) { throw "公开任务无法加载" }
```

预期使用 Python 3.11+，上游提交为 `56c25554768a7eeb9b493361f4243ef330dbff8b`。本地测试应全部通过，A 任务加载 3 个初始子 Agent。缺少上游时按 [README](README.md) 准备上游源码。不要在已有改动的仓库中强制切分支。

| 检查项 | 上次实测基线 | 历史对照版本 |
|---|---|---|
| PAIR | `81a4d56` 加测试构建覆盖 | `feat/chengsi` 的 `ea22921` |
| 缓存回写 | Proxy 成功后调用 Prefill 的 `/completed` | 这条回写已移除。单独验证预测器是否维护历史 |
| 空闲测速 | 默认关闭 | 默认间隔 30 秒，实际是否触发依赖引擎和空闲状态 |

本地 HEAD 不能证明远程程序版本。复用时核对远程部署记录、源码或二进制指纹，未知则在报告中写“远端版本待核实”。测当前代码时将所测提交、构建覆盖、控制机 Prefill 代码版本一起记录。复现基线时避免混用新旧 Proxy 和 Prefill。若要排除探针流量，在测试部署的 config.json 显式设置 `"tpot_probe_seconds": 0` 后重启并核验，另开一组测试默认配置。保留原始配置。

## 2. 在线预检与恢复

| 角色 | 上次实测环境 | 应检查的证据 |
|---|---|---|
| 入口 M5 | SSH 别名 pair-entry | Proxy 1234、Estimator 8261、Splash 18081 |
| 对端 M5 | SSH 别名 pair-peer | 同上，两机相互发现并已建立信任 |
| 控制机 | Windows，当前仓库 | mf_router 18201、splash_bridge 18202、两条 SSH 隧道 |
| 两台 Mac 的部署目录 | `~/pair-bench-1215` | `config.json`、`bin/`、`broker.log`、`splash.log` |

两机目标为 Splash 1.5.0、Qwen3.8-27B-UD-Q4_K_M、DFlash2、16K 上下文、K=1。使用真实 mmlu_edge_joint 和 ONNX 长度预测，沿用 M4 Pro 的 Prefill/Decode 测速表，查表用 GPU、CPU 负载，不用带宽。测试构建将 Splash 接到 PAIR 的 lmstudio 兼容入口。一个模型的两个别名不能计成两个节点。

```powershell
$ports = @('--proxy-port','18405','--estimator-port','18505')
function Read-PairBenchJson([string]$Url) {
    $raw = curl.exe --noproxy '*' -fsS --max-time 8 $Url
    if ($LASTEXITCODE) { throw "无法读取 $Url" }
    $raw | ConvertFrom-Json
}
function Read-SplashSubmitted {
    foreach ($port in 18305,18304) {
        $raw = curl.exe --noproxy '*' -fsS --max-time 8 "http://127.0.0.1:$port/metrics"
        if ($LASTEXITCODE) { throw "Splash 指标不可用 $port" }
        $count = $raw | Select-String '^splash_requests_submitted_total\s+'
        if (-not $count) { throw "提交计数缺失 $port" }
        [pscustomobject]@{Port=$port; Submitted=[double](($count.Line -split '\s+')[1])}
    }
}
foreach ($port in 18505,18504) {
    $s = Read-PairBenchJson "http://127.0.0.1:$port/status"
    $s | Select-Object qualityUrl,qualityReady,decodeEnabled,decodeSeconds
    $s.hosts | Format-Table host,advertisedModels,loadedModels,secondsSinceNodeSnapshot,secondsSinceGpuSample,activeWorkloads
}
foreach ($port in 18405,18305,18304) {
    (Read-PairBenchJson "http://127.0.0.1:$port/v1/models").data | Select-Object id,owned_by
}
Read-PairBenchJson 'http://127.0.0.1:18201/health'
Read-SplashSubmitted
& $py benchmark/pair_replay.py @ports --check-only
if ($LASTEXITCODE) { throw "预检失败，先恢复服务" }
```

开始前确认两端状态中的两个 UUID 一致、清单年龄小于 300 秒、模型已驻留、Quality 和 Decode 就绪。检查实际进程，质量服务须加载真实权重，不能只看 qualityReady。检查两台 Mac 的 18200 指向控制机 18201，18202 指向控制机适配器。上次的 9301–9303 为其他实验的替代服务。检查适配器的两个 UUID 与端口映射及入口 origin。确认测试窗口内有无其他流量，记录背景负载。

**恢复顺序**见 [双机部署说明](README.md#两台-m5-自建测试环境)。先查现存服务和端口归属，仅恢复缺失项。全新部署时先创建 `benchmark/runs`，准备服务源码、mac_pair.sh、build_splash.py 与本地模型，各机启动 Splash，启动控制机质量服务、SSH 隧道与适配器，最后启动两台 Broker。重启模型后同步清理适配器预测历史。用已有 SSH 配置或安全凭据，不把密码写入脚本、报告或 Git。遇到 SSH 主机密钥变更先核实身份。

## 3. 快速跑一轮

在入口机记录本轮开始前的 broker.log 行数和进程 PID。下面的函数每次只运行一组，记录独立输出目录。请在无人同时运行 benchmark 的窗口使用，以免混淆新目录。

```powershell
function Invoke-PairBenchCase {
    param([string]$Case, [string]$Mode, [int]$Concurrency, [int]$Steps, [int]$Tokens)
    $before = @(Read-SplashSubmitted)
    $existing = @(Get-ChildItem benchmark/runs -Directory | Select-Object -ExpandProperty Name)
    Get-Date -Format o
    & $py benchmark/pair_agents.py @ports --case $Case --mode $Mode --concurrency $Concurrency --steps $Steps --max-tokens $Tokens
    $code = $LASTEXITCODE
    Get-Date -Format o
    $after = @(Read-SplashSubmitted)
    foreach ($i in 0,1) {
        [pscustomobject]@{Port=$after[$i].Port; Delta=($after[$i].Submitted-$before[$i].Submitted)}
    }
    $runs = @(Get-ChildItem benchmark/runs -Directory | Where-Object { $_.Name -match '^\d+$' -and $_.Name -notin $existing })
    if ($runs.Count -ne 1) { throw "新运行目录数量异常，请核对预检与并行任务" }
    $dir = $runs[0].FullName
    Write-Output $dir
    Get-Content "$dir/summary.json"
    Get-Content "$dir/trace.jsonl" | ConvertFrom-Json | Where-Object event -eq request |
        Format-Table role,messages,http,ok,finish_reason,elapsed_s,model
    if ($code) { throw "本轮失败，保留 $dir 并排查" }
}
$caseA = 'data-recovery-service'
$caseB = 'mab-dependency-unblock-0de81e81ac'
Invoke-PairBenchCase $caseA async 1 2 1024
```

A1 成功后检查两端空闲，执行 `Invoke-PairBenchCase $caseA async 2 2 1024`。不要对聊天请求传入 model。上游任务可能提前结束，实际请求数以 trace 为准。

## 4. 测试矩阵与判定

| 编号 | 目标 | 参数或操作 | 验收证据 |
|---|---|---|---|
| A1 | 单并发多轮 | 第 3 节命令 | 主、子 Agent 都有真实回复，后续消息包含历史，Proxy 可追溯 |
| A2 | 双并发选路 | A，async，2 并发，2 步，1024 | 汇总两端派发数。只选中一台时检查负载、缓存、冷却和不可评分原因，不要求平均分配 |
| B | 同步交付对照 | `Invoke-PairBenchCase $caseA linear 2 2 3072` | 检查回复和工具调用；比较模式时另跑相同 3072 上限的 Async |
| C | 切换任务 | `Invoke-PairBenchCase $caseB async 2 3 2048` | 两个初始子 Agent，记录截断、工具调用和完成状态 |
| D | 发现清单有效期 | 两端都就绪后每 30 秒读一次 /status，持续至少 320 秒，期间不重启；随后重跑 A1 | 两机始终可见，清单年龄始终低于 300 秒且发生回落，最终请求成功 |
| E | KV 对选路的影响 | 同一任务连续两次，与不同前缀对照，保持请求参数和背景负载一致 | 同时记录候选预测命中、实际节点、usage 中 cached_tokens 与时延。缺少预测证据时只报告实际命中 |
| F | 忙节点 Waiting | 一台执行长请求期间投递第二个请求，对照空闲状态 | 记录队列计数、任务键、预测剩余时间及两端评分。当前适配器遇忙返回不可用，标记“暂不支持”，不能视作已验证 |

每组先试跑一次。正式比较建议至少重复 3 次、交替组别顺序，分别报告冷、热缓存及后台负载。请求级 P95 对小样本极敏感。未控制输出长度、缓存和负载时，不据单轮结果判断算法收益。

## 5. 证据、排障与交付

- 入口机执行 `grep 'proxy request complete' ~/pair-bench-1215/broker.log | grep 'chat/completions'`，仅提取本轮新增行的 id、node_id、status 和 duration_ms。按本轮日志与两个 Splash 提交计数增量核对。18305 对应入口机，18304 对应对端机。重试、探针、后台流量、计数器重置均可能导致差异。无法一一关联就只报告汇总。
- 每轮保留 `benchmark/runs/<时间戳>/trace.jsonl` 和 `summary.json`。分别看 requests、http_200、failed_requests、length_stops、main_requests、child_requests、p50_s、p95_s、episode_s。可解析回复数为 requests 减 failed_requests。HTTP 200 也可能为空回复；length 不一定解析失败。未返回的 usage/cache 字段标缺失。时延分位数只覆盖可解析回复。
- 503 先查各节点清单年龄及 broker.log 的 `host cannot be scored`、`prefill unavailable`。若 Waiting 为 503，查 Splash 的 scheduler_queued、scheduler_prefilling、scheduler_decoding。不可将缺失队列填零。若清单一直变老，核实 scanner 构建覆盖及真实清单查询是否成功，保留超时证据。
- 首次 Linear 使用 1024 曾产生空回复。保留原失败，再单独用 3072 重测。检测到新旧版本混用、直连引擎、Mock 或只有一个可见节点时，停止双机验收并标明阻塞。
- 单轮链路通过要求主、子请求存在，所有请求可解析，Proxy 有真实派发证据。双机执行通过还需至少一次在各机实际派发的证据。单独报告多轮历史、有效期、KV、Waiting 覆盖，不以请求成功代替功能通过。
- 回报模板为「版本与运行目录｜任务、模式、并发、步数、输出上限｜HTTP 成功数、可解析数、截断数｜.5/.4 派发数｜P50、P95、总耗时｜缓存与后台负载｜失败原因、未验证项、是否保留部署」。仅清理本次启动且无需保留的资源，不关闭共享服务。
- 上游克隆和本地报告均被 Git 忽略。原始数据留在 runs 下，不提交凭据、日志、模型权重或完整提示词。
