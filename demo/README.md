# Demo（计划书 8.3 节）

本地网页：选一张测试图，拖动平移量，选择扰动哪一期、参考哪一期，并排看两期输入、预测叠加图（TP 绿 / FP 红 / FN 蓝）和 P1/P2/P3 三种约定下的 F1。

**演示用，不进报告：** 页面上的数字由本机 MPS/CPU 算出，与云端 GPU 的数值实现不同；扰动是普通整数平移（零填充），不是登记的 S 栈参数。报告数字全部来自云端。

![screenshot](screenshot_cache_aug16_ecc.jpg)

*Cache mode: BIT + AUG16, A perturbed by 16 px to the left, reference B, ECC registration.*

## 启动

```bash
.venv/bin/python demo/server.py            # 实时推理模式，浏览器打开 http://127.0.0.1:8790
.venv/bin/python demo/server.py --mode cache   # 页面初始就用预计算缓存
```

只用标准库 `http.server`，没有额外依赖（numpy / opencv / torch 来自项目 `.venv`）。设备默认 MPS，可用环境变量 `DEMO_DEVICE=cpu` 改成 CPU。

## 预计算缓存（现场网络或算力出问题时切换）

```bash
.venv/bin/python demo/build_cache.py --models author bit_seed0 bit_seed1 base_seed0 bit_aug8_seed0 bit_aug16_seed0     # 6 个模型约 40 分钟（MPS）
```

缓存只存预测掩码（每个 PNG 的 bit0 = 变化，bit1 = 有效区），6 个模型共 3600 个掩码、约 40 MB，上限 300 MB；输入图和叠加图在页面请求时由原图重新生成，所以缓存模式和实时模式画面相同（`tests/test_demo.py` 对 6 个模型 × 3 种查询共 18 个组合逐项比对，F1 和叠加图完全一致）。缓存模式下滑块步长为 4 px（0、4、…、24）。缓存目录 `demo/cache/` 不入库，换机器后重新运行上面的命令。

## 控件

| 控件 | 说明 |
|---|---|
| Test image | 固定规则选出的 8 张（`core.select_images`：种子 2026，从标签变化像素 ≥ 5000 的测试原图里抽取，不看任何模型输出） |
| Model | 作者权重、BIT seed 0/1、Base CNN、AUG8、AUG16（共 6 个，权重加载时核对 SHA256）；参考均衡模型是组员 R 栈的模型，输入约定不同，保持灰色占位 |
| Perturbed / Reference | 扰动 A 或 B；输出画在 A 或 B 的坐标系。（B,A）= P1，（A,B）= P2，（B,B）= P3，（A,A）= P3 的 A 扰动对应版本 |
| Shift / Direction | 平移 0–24 px，右/左/下/上。旋转滑块保留接口，暂未启用 |
| Registration | `none`，或 ECC + 32 px 拒绝规则（只作用于 A 扰动分支，即 P2 的 F1 和（A,·）组合；ECC 用 F4 的实现，含标签排除掩膜，仅演示） |
| Mode | 实时推理 / 预计算缓存 |

右下角的 meta 行显示模型耗时和整个请求耗时。

## 响应时间（本机 M4 Pro，MPS，单张 1024×1024）

- 一次请求要推理两次（B′ 一次，A′ 一次，P1/P3 共用 B′ 的预测）。
- 预热后：模型耗时约 0.36–0.5 s，整个请求约 0.6–0.7 s；第一次请求包含加载权重，约 1–6 s。
- 缓存模式：不做推理，整个请求约 0.2 s（实测，含原图读取和叠加渲染）；构建用时：2 个模型约 9 分钟，另 4 个模型约 23 分钟。

## 权重位置

权重不在 git 里。`models.json` 每项：`id`、`label`、`net`（`define_G` 的网络名）、`sha256`，以及 `checkpoint`（相对仓库根目录）、`paths`（相对 `project/` 的本地路径）或 `release_file`。从 GitHub Release `formal-phase-weights` 下载后，设环境变量 `DEMO_WEIGHTS_DIR=<下载目录>` 即可；加载前会核对 SHA256，不一致就拒绝。新增模型：在 `models.json` 加一项，再运行 `build_cache.py --models <id>`。

## 文件

`server.py` 服务与接口；`core.py` 推理、扰动、ECC、计分、渲染、缓存；`index.html` 页面；`build_cache.py` 缓存构建；`models.json` 模型登记。
