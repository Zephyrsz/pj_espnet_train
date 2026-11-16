# Checkpoint 试听服务实施计划

目标：为已运行的 JSUT VITS 实验增加独立 CPU HTTP 推理及 A/B 试听，不改训练脚本、实验锁、环境依赖或 GPU 调度。

已确认范围：固定快照版本、输入日语、同文本 A/B、WAV 播放/下载、版本与耗时可追溯。默认 CPU 2 线程、一次一条合成；服务只绑定 loopback，通过 SSH 隧道访问。

## 文件与边界

- `registry.py`：固定版本目录、文件哈希、原子发布、重复 ID 拒绝、词表内嵌；导入仅经 CLI。
- `engine.py`：严格 ESPnet 权重加载、固定随机种子、单模型缓存、推理计时、音频和元数据保存。
- `server.py`：stdlib ThreadingHTTPServer，health/models/synthesize/runs/audio 和静态页面；忙碌 409、文本限长 200 字、JSON body 限 8 KiB。
- `cli.py`：import/list/serve；注册版本与正在训练的目录隔离，显式版本不跟随 latest。
- `web/`：中文操作界面、日语输入、两版本对照、试听记录、状态和错误提示；无 CDN。
- `deploy.py`：复用 thor_server 的 remote.py/connect.cfg，部署不可变代码版本并建立本地隧道；不输出口令。
- `tests/`：stdlib unittest，文件系统/HTTP/并发/错误真实执行；昂贵 ESPnet 推理使用明确的测试后端替身，真实 CPU 推理在 Thor 验收。

## 执行顺序

1. 先写版本注册及 HTTP 测试，验证其因缺失功能失败。
2. 实现注册表、推理与 HTTP，覆盖重复版本、损坏文件、请求校验、串行/忙碌、WAV/元数据。
3. 实现 A/B 页面：相同文本/种子/参数，先后请求两版本，保留比较结果；不使用保留 eval 集选模。
4. 在本地跑测试与语法检查，部署 Thor 独立 release，导入 100k/200k 和已保存的近期快照。
5. CPU 实际合成每个版本；验证 WAV 与元数据、浏览器桌面/手机布局、A/B 和错误状态；核对训练继续推进。
6. 记录访问方式、API、导入步骤、可重复推理参数、基准限制与验收结果。

不要把训练权重大小称作最终手机包大小；warm RTF 不含加载，不代表 iPhone。服务仅用于内部验证，不作为公网生产 HTTP 服务。
