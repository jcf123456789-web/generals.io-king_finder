# Generals.io King Finder（实时辅助找王插件）

基于 **1.44M 事件驱动轻量神经网络（Route A FogObs v2 EMA）** 与 **ONNX Runtime 纯 CPU 推理引擎** 的 [Generals.io](https://generals.io/) 1v1 实时王位概率热力图辅助插件。

- **零游戏外信息 / 严格合法观测**：仅读取浏览器页面中玩家肉眼合法可见的棋盘、tick 0 迷雾山/城轮廓、双方总兵力/总领土与历史观测事件，不读取任何隐藏内存或作弊接口。
- **极轻依赖（免装 PyTorch）**：内置 `5.59 MB` 单文件 ONNX 模型（`models/best_routeA_fogobs_v2_ema.onnx`），仅需安装 `numpy` + `onnxruntime`（共 ~35 MB），纯 CPU 即可流畅运行。
- **毫秒级响应**：在普通笔记本 CPU（2 线程）上，单次前向推理仅 **`~12 ms`**，开局自动 4 折 D4 对称测试时增强（4× TTA）仅 **`~52 ms`**（远快于游戏 500 ms/tick 的刷新周期）。

---

## 核心模型指标（600 局零泄露独立测试集）

内置模型 `Route A FogObs v2 EMA` 在 30,557 局 1v1 人类对局（叠加 8 折 D4 对称增强）上完成三阶段迷雾障碍后训练，独立测试集表现如下：

| 测试子集 | 推理模式 | `king_nll` ↓ | 单格 `Top-1` ↑ | `3×3` 追踪命中 ↑ | `fog_obs` 误判率 ↓ |
|---|---|---:|---:|---:|---:|
| **全量 600 局 (`full_600`)** | 1× (`T=1.10`) | `3.1398` | `16.64%` | `54.61%` | `0.00%` |
| **全量 600 局 (`full_600`)** | 8× D4 TTA (`T=1.10`) | `3.1051` | `17.62%` | `55.80%` | `0.00%` |
| **高手长局 (`ex06_300`)** | 8× D4 TTA (`T=1.10`) | **`2.9172`** | **`21.05%`** | **`60.41%`** | `0.00%` |
| **常规随机局 (`random_300`)** | 1× (`T=1.10`) | `3.3858` | `12.41%` | `48.27%` | `0.00%` |

*(注：合法候选格均匀随机先验 NLL ≈ `5.6`；模型在无推理硬规则掩码的情况下，自主将迷雾障碍格的 Top-1 误判压至 `0.00%`、总概率质量压至 `< 0.06%`。)*

---

## 快速开始（3 分钟上手）

### 第一步：下载发行包
从本仓库的 **[Releases](../../releases)** 页面下载最新版 `generals-king-finder-v1.0.0.zip` 并解压到任意本地目录（或直接 `git clone` 本仓库）。

### 第二步：启动本机推理服务（端口 `8768`）
需要本机已安装 **Python 3.9+**（支持 Windows / macOS / Linux）。

- **Windows 用户**：直接双击根目录的 **`start_king_finder.bat`**（首次运行会自动安装 `numpy` 与 `onnxruntime`）。
- **macOS / Linux 用户**：在终端运行：
  ```bash
  chmod +x start_king_finder.sh
  ./start_king_finder.sh
  ```
- 看到以下日志即说明启动成功（保持该终端窗口开启）：
  ```text
  Route A FogObs v2 EMA (backend=onnxruntime, fog_obs=True, T=1.1) ready at http://127.0.0.1:8768
  ```

### 第三步：在 Edge / Chrome 加载浏览器扩展
1. 打开扩展管理页：
   - Edge：地址栏输入 `edge://extensions`
   - Chrome：地址栏输入 `chrome://extensions`
2. 打开页面中的 **「开发人员模式（Developer mode）」** 开关。
3. 点击 **「加载解压缩的扩展（Load unpacked）」**，选中解压目录中的 **`browser-extension`** 文件夹。
4. 打开 [https://generals.io/](https://generals.io/) 进入任意 **1v1 标准模式**对局，页面将自动出现找王辅助面板，显示 **`本机模型已连接 · Route A FogObs v2 EMA`**。

### 第四步：可选配置（自动识别己方用户名）
在扩展面板点击「设置」（或在扩展管理页打开「扩展选项」），填入你的 Generals.io 用户名后，每局开局无需手动选择己方颜色，会自动绑定并实时渲染敌方王位热力图。

---

## 项目目录结构

```text
generals-king-finder/
├── README.md                              # 使用手册与模型说明
├── requirements.txt                       # 极简依赖（仅 numpy + onnxruntime）
├── start_king_finder.bat                  # Windows 一键启动脚本
├── start_king_finder.sh                   # macOS / Linux 一键启动脚本
├── server/
│   ├── live_server.py                     # 本机 127.0.0.1:8768 ONNX 推理服务
│   └── online_inputs.py                   # 因果观测流处理（迷雾障碍编码 + 动作差分）
├── models/
│   └── best_routeA_fogobs_v2_ema.onnx     # 1.44M Route A FogObs v2 终局权重（5.59 MB）
└── browser-extension/                     # Chrome / Edge MV3 浏览器扩展源码
    ├── manifest.json
    ├── background.js
    ├── content.js
    ├── options.html
    └── options.js
```

---

## 常见问题（FAQ）

- **Q：页面提示“本机预测服务未连接（8768）”？**  
  A：请确认 `start_king_finder.bat`（或 `start_king_finder.sh`）窗口正在运行，并可在浏览器访问 `http://127.0.0.1:8768/health` 检查是否返回 JSON 状态。
- **Q：支持 2v2 / FFA / 特殊地形（沼泽、沙漠、瞭望塔）吗？**  
  A：当前模型仅针对 **1v1 标准地图（最大 `23×23`，无特殊地形）** 训练和验证，非 1v1 或含特殊地形的房间会自动跳过推理。
- **Q：想要更低 CPU 占用或自定义端口/温度怎么办？**  
  A：启动服务时支持命令行参数：
  ```bash
  python server/live_server.py --port 8768 --threads 2 --temperature 1.10
  ```

---

## 声明与许可

- 本项目仅作为**部分可观测动态环境下的信念状态估计（Belief State Estimation）科研原型与个人复盘/学习辅助工具**开源，请尊重竞技游戏社区规则与公平对战环境，勿用于天梯作弊。
- 代码与模型基于 [MIT License](LICENSE) 开源。
