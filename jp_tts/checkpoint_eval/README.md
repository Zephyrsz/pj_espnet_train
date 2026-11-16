# 日语 TTS 快照试听服务

独立的内部验证工具：从正在训练的 ESPnet VITS 实验导入固定权重，输入日语，在同一页面对照不同版本并播放、下载 WAV。服务不获取训练实验锁，不改冻结的训练脚本或配置；导入后的版本不跟随 `latest.pth`，也不受训练侧只保留最近 10 个 epoch 的清理影响。

默认 CPU 2 线程、一个模型缓存、一次一条推理。无需给 Thor 训练 `.venv` 安装新的 Web 框架；HTTP、版本存储和测试使用 Python 标准库，真实推理复用已有 ESPnet/PyTorch/PyYAML/soundfile。此服务用于快照试听验证，默认绑定 loopback，可显式启用本机内网 IPv4 直连；也支持指定 HTTPS 域名的 Tailscale Funnel 转发。

## 已部署位置与打开页面

- 远端服务：`/app/jp_tts_tr/services/checkpoint_eval/`。
- 数据：`data/versions/<id>/`；试听音频和参数：`data/runs/<run-id>/`。
- 代码：`releases/<revision>/`，当前路径记录在 `current-release.txt`。
- 日志：`logs/server-<revision>.log`。恢复 checkpoint/训练日志仍在原实验目录。
- 默认使用 `127.0.0.1:18765`；启用 `--lan` 后同时监听 Thor 的指定内网 IPv4 地址，见下文。

在本机项目根目录打开隧道（既有隧道可用时直接复用）：

```bash
python3 jp_tts/checkpoint_eval/deploy.py tunnel
```

浏览器访问 **http://127.0.0.1:18765/**。若本地端口已被其他服务占用，使用 `--local-port 18766` 后访问相应端口。隧道需要保持运行；机器或网络重启后重跑此命令。

## 内网直连（当前使用方式）

在本机项目根目录部署或重新扫描 Thor 的内网 IPv4 地址：

```bash
python3 jp_tts/checkpoint_eval/deploy.py deploy --restart --lan
```

`--lan` 从 Thor 的网卡读取已分配给已启用接口的 IPv4 地址，筛选 loopback、RFC1918、Tailscale CGNAT 和 link-local 地址，逐地址监听 `18765`，不使用通配监听地址。监听清单保存在远端 `listen-addresses.json`；后续普通部署沿用，网卡/DHCP 地址改变时重跑上述命令刷新。每个入口都使用同一个模型缓存和全局推理锁。

Thor 当前入口：

| 地址 | 访问条件 |
|---|---|
| `http://192.168.3.11:18765/` | 同一局域网，有线网卡 |
| `http://192.168.3.117:18765/` | 同一局域网，Wi-Fi 网卡 |
| `http://127.0.0.1:18765/` | Thor 本机；在 Mac 上使用此地址仍需 SSH 隧道 |
| `http://100.64.38.65:18765/` | 已加入同一 Tailnet 的设备，无需 Funnel |
| `http://192.168.55.1:18765/` | 经 USB 网桥接入的设备，需该链路连通 |
| `http://172.17.0.1:18765/` | Thor Docker 网桥上的容器 |

直接访问 IP 时，页面和 API 都使用同一 `http://IP:18765` origin；不能用另一台设备自己的 `127.0.0.1` 代指 Thor。默认命令行仍只监听 loopback，手动多地址运行可重复传入 `serve --listen-address 127.0.0.1 --listen-address 192.168.3.11`。

## Tailscale Funnel 公网入口（后续可启用）

Thor 的 Tailscale DNS 名称为 `thor.tail28f6d7.ts.net`。在本机执行以下命令，将这个 HTTPS origin 配置到应用并重启本试听服务：

```bash
python3 jp_tts/checkpoint_eval/deploy.py deploy --restart \
  --public-origin https://thor.tail28f6d7.ts.net
```

部署将 origin 保存到远端 `public-origin.txt`，后续部署默认沿用。服务接受 localhost、已配置监听的内网 IP 和显式配置的域名，不信任 `X-Forwarded-Host`，公网浏览器 POST 必须匹配同一 HTTPS origin。

在 Thor 上启用 Funnel（需要 Tailnet 管理后台已允许此节点使用 Funnel）：

```bash
sudo tailscale funnel --bg --yes --https=443 http://127.0.0.1:18765
tailscale funnel status
```

若命令返回 `Funnel is not enabled on your tailnet`，需要 Tailnet 管理员打开命令返回的官方启用链接；此时尚未公网发布。启用成功后，入口为 `https://thor.tail28f6d7.ts.net/`，访问者无需安装 Tailscale 或建立 SSH 隧道。页面、版本列表、试听历史和合成 API 共用这个公网入口，无额外账号登录。

关闭本入口：`sudo tailscale funnel --https=443 off`。原来的 localhost 服务和 SSH 访问仍可使用。Funnel 的 `--bg` 配置由 tailscaled 保存，但 Python 应用当前仍需单独启动；本流程不安装系统开机启动任务。

## 使用页面

1. A 选基准快照，B 选对照快照，输入相同日语文本（最多 200 字）。
2. 点“生成 A/B 对照”，两个版本按顺序生成；只测一个版本可点“只生成 A”。
3. 播放结果，比较误读、漏字/重复、停顿、句尾、噪声、自然度。播放器之间不会同时播放。
4. 可下载 WAV 和参数 JSON；最近 30 条记录会在页面展示，完整文件保存在服务端。

同一次 A/B 固定文本、seed、语速及噪声参数。默认 seed=777、speed=1.0、noise_scale=0.667、noise_scale_dur=0.8；语速使用 `alpha=1/speed`，倍率越大越快。配置/模型 SHA-256、CPU 线程、实际音频长度及推理参数记录在每条结果中。

RTF=包含日语前端的合成时间/音频时长，**不含模型加载和预热**。页面单独展示加载/预热耗时。换版本会卸载旧模型再加载新模型，首次请求也包含 Python/ESPnet 初始化，因此等待较长。请求响应保留 `request_seconds` 供区分服务等待开销。Thor 上共享负载、CPU 架构不同；这里的 RTF 不是 iPhone 基准，也不包含网络或播放端延迟。

服务保留生成结果，不自动删除或替换已有版本。持续大量试听前应检查磁盘；目前只列出最近 30 条，历史目录可按需要归档后清理。试听测试应使用 dev 或自编句子，eval 留到选模冻结后。

## 导入新的快照版本

以下命令在 **Thor shell** 执行，版本 ID 不可重复或覆盖。显式指定已保存的 `Nepoch.pth`；不要传恢复用的 `checkpoint.pth`。

```bash
SERVICE=/app/jp_tts_tr/services/checkpoint_eval
RELEASE=$(cat "$SERVICE/current-release.txt")
EXPERIMENT=/app/jp_tts_tr/exp/jsut_basic5000_vits_prosody_v1
/app/jp_tts_tr/.venv/bin/python "$RELEASE/cli.py" \
  --data-root "$SERVICE/data" import \
  --experiment "$EXPERIMENT" \
  --model "$EXPERIMENT/milestones/200epoch.pth" \
  --id jsut-200k-review --label '200k · 复核版本'
```

换成实际存在的较新 epoch 文件和新的 `--id` 即可。导入先复制完成的源文件、检查复制前后的 stat、检查权重为有限 tensor 字典、内嵌原词表并写入哈希，再原子发布版本目录。首次推理会以 `strict=True` 校验完整模型参数与配置。服务正运行时可以导入，刷新页面版本列表即可。

列版本：

```bash
/app/jp_tts_tr/.venv/bin/python "$RELEASE/cli.py" --data-root "$SERVICE/data" list
```

## HTTP API

| 方法 | 路径 | 返回 |
|---|---|---|
| GET | `/api/health` | CPU 线程、当前加载版本、idle/loading/synthesizing 状态 |
| GET | `/api/models` | 固定版本清单、训练步数、模型/配置哈希 |
| POST | `/api/synthesize` | 201：run ID、音频 URL、参数、音频长度、RTF 等 |
| GET | `/api/runs` | 最近 30 条结果 |
| GET | `/api/runs/<id>` | 单条参数及指标 JSON |
| GET | `/api/runs/<id>/audio` | WAV，22,050 Hz mono PCM16 |

本机调用已建立的隧道：

```bash
curl --fail-with-body http://127.0.0.1:18765/api/synthesize \
  -H 'Content-Type: application/json' \
  -d '{"version":"jsut-200k","text":"今日は良い天気ですね。","seed":777,"speed":1.0}'
```

错误：400 参数无效，404 版本/记录不存在，409 推理忙碌（不排长队），413 body 过大，415 Content-Type 不支持，500 模型加载或合成异常。HTTP 不开放任意文件路径、模型导入、删除或替换接口。

## 部署或重新启动服务

本机执行，连接参数只从现有 `thor_server/remote.py` 与 `connect.cfg` 读取；可选口令仅经临时 askpass 提供给 SSH，不写入服务配置和日志：

```bash
python3 jp_tts/checkpoint_eval/deploy.py deploy --import-defaults
python3 jp_tts/checkpoint_eval/deploy.py tunnel
```

`--import-defaults` 导入 100k/200k 里程碑及命令执行时已保存的最近快照；已存在的固定版本只核对哈希，不替换。代码修改后重新部署用 `deploy --restart`，只会停止 **PID、命令路径和服务健康标识均匹配且空闲** 的本服务，不触碰训练进程。不会自动安装/升级依赖或设置系统开机启动。

也可在 Thor 前台运行：

```bash
/app/jp_tts_tr/.venv/bin/python "$RELEASE/cli.py" --data-root "$SERVICE/data" serve --port 18765 --threads 2
```

## 验证

```bash
python3 -m unittest discover -s jp_tts/checkpoint_eval/tests -v
python3 -m compileall -q jp_tts/checkpoint_eval
node --check jp_tts/checkpoint_eval/web/app.js
```

单元/HTTP 测试使用明确的合成后端替身，不能替代真实模型验收。实际 CPU 合成、WAV 校验和桌面/手机宽度截图证据位于本地 `reports/2026-11-05/`。没有以波形非空代替日语母语听审或 MOS/CER，也没有把此实验的 JSUT 音色当作目标说话人适配结果。
