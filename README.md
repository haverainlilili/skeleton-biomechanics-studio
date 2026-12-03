# Skeleton Biomechanics Studio · 双引擎 3D 动作仿真与动捕净化工作台

面向运动科学与动作驱动视频生成的 Web 3D 生物力学仿真与对比工作台，集成 **OpenSim 4.6 解剖骨骼** 与 **Meta MHR v1.2 人体蒙皮模型** 双引擎并排渲染、无标记动捕数学去抖滤波及 3D 驱动写实视频录制管线。

## 演示视频与效果案例

### 1. 3D 骨骼驱动 → MiniMax-H3 写实视频生成对比

同一套去抖净化后的 3D 动作序列分别经 **OpenSim 4.6 解剖骨骼** 与 **Meta MHR v1.2 蒙皮骨架** 渲染导出驱动视频，再对接下游写实视频生成模型（MiniMax-H3 `ref2va`），在标准深蹲与膝盖内扣（Knee Valgus）临床错姿下均实现精准动作迁移：

| OpenSim 4.6 解剖骨骼驱动 → 写实标准深蹲 | Meta MHR v1.2 膝盖内扣错姿驱动 → 写实错姿深蹲 |
| :---: | :---: |
| ![OpenSim 4.6 3D 骨骼驱动写实深蹲](assets/demos/demo_opensim_to_realistic.gif) | ![Meta MHR 膝盖内扣错姿驱动写实深蹲](assets/demos/demo_mhr_valgus_to_realistic.gif) |
| [点击查看高清原版 MP4（493 KB）](assets/demos/demo_opensim_to_realistic.mp4) | [点击查看高清原版 MP4（328 KB）](assets/demos/demo_mhr_valgus_to_realistic.mp4) |

### 2. WebGL 双引擎 3D 生物力学对比工作台

基于 React + TypeScript + Three.js 构建的实时双引擎工作台，左侧为 **OpenSim 4.6（22 刚体 / 81 块 CT 解剖骨）**，右侧为 **Meta MHR v1.2（127 关节 + 半透明体表 LBS 蒙皮，MPJPE 11 mm）**，支持同源光学动捕动作同步播放、足底落地基准圈检测、实时关节角对照及一键对比视频导出：

![双引擎 3D 生物力学对比工作台](assets/demos/studio_workbench_ui.png)

工作台内置**实采错姿（UI-PRMD）平滑过渡**与**临床错姿动态耦合调控**，拖动膝盖内扣（`+18°`）、腰椎圆背（`+16°`）等 7 项生物力学参数滑块即可在双 3D 引擎上实时联动变形，并触发 ACL/髌股与腰椎间盘剪切高风险告警：

![临床错姿动态耦合与实时生物力学风险预警](assets/demos/studio_fault_analysis_ui.png)

### 3. 相位对齐验证与动捕数学去抖量化指标

按动作周期 **0% / 25% / 50% / 75% / 100%** 抽取 3D 驱动视频（`Driving`）与写实生成结果（`H3`）进行逐相位对齐检验，下蹲深度、躯干前倾角与起立节奏保持高度一致：

![3D 驱动视频与写实生成相位对齐矩阵](assets/demos/phase_alignment_matrix.png)

针对无标记视觉动捕与跨域重定向常见的抖动与极点翻转问题，离线净化管线（`scripts/build_opensim_assets.py`、`scripts/build_mhr_assets.py`）与全量审计脚本（`scripts/audit_motion_library.py`）的量化改善如下：

| 生物力学净化指标 | 净化前（原始重建） | 净化后（滤波与连续性修复） | 改善幅度 | 核心算法机制 |
| :--- | :---: | :---: | :---: | :--- |
| **臂轴突变**（单帧最大角跃变） | `78.4°` | **`6.7°`** | **-91.5%** | 7 点中值去毛刺 + 5.0 Hz 零相位 Butterworth 低通滤波 |
| **质心抖动**（逐帧 CoM 偏移） | `30.5 mm` | **`8.1 mm`** | **-73.4%** | 零相位低通滤波 + 奇异区姿态收敛与足底落地约束 |
| **膝极翻转**（极点跳变 / 反号） | `155.2°` | **`0°`** | **100% 消除** | 全关节四元数半球连续性修复（`dot >= 0`）+ 闭环审计 |

## 核心特性

- **双引擎实时并排对比**：基于 React + TypeScript + Three.js，支持 OpenSim 解剖骨骼与 Meta MHR 127 关节人体蒙皮同步播放、视角联动与临床风险姿态调节。
- **无标记动捕信号数学净化**：`scripts/build_opensim_assets.py` 与 `scripts/build_mhr_assets.py` 引入 7 点中值去毛刺 + 5.0 Hz 零相位 Butterworth 低通滤波、奇异区收敛及全关节四元数半球连续性修复（`dot >= 0`），显著消除动作突变（`78.4° → 6.7°`）、质心抖动（`30.5 mm → 8.1 mm`）与膝极翻转（`155.2° → 0°`）。
- **动作库审计与驱动视频导出**：内置 `scripts/audit_motion_library.py` 校验四元数反号与首尾闭环误差，并支持录制 3D 驱动视频对接下游视频生成模型（如 MiniMax-H3）。

## 快速启动

```bash
npm install
npm run dev
```

构建生产静态资源：

```bash
npm run build
```

## 第三方数据集与模型资产说明

- `public/models/` 内含已完成归属标注的轻量演示模型与对应开源许可（详见 [`public/models/ATTRIBUTION.md`](./public/models/ATTRIBUTION.md)、`DESK_BREAK_LICENSE.txt`、`MESH2MOTION_LICENSE.md`）。
- 完整原始动捕数据集（OpenSim / CMU BVH / UI-PRMD / IntelliRehabDS / Meta MHR 原始包）因体积与第三方授权条款未随仓库分发，请按需通过 `scripts/fetch_mocap_datasets.py` 或各官方主页自行下载后再运行离线构建脚本。
- 远端视频驱动批量脚本通过环境变量 `H3_SSH_HOST` 指定 GPU 服务器地址。

## 开源许可

本仓库自研应用与脚本代码采用 [MIT License](./LICENSE) 开源；`public/models/` 中引用的第三方 3D 解剖与动作资产分别沿用其原始开源协议（如 CC BY-SA 2.1 Japan），不受 MIT 重新授权。
