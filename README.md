# Skeleton Biomechanics Studio · 双引擎 3D 动作仿真与动捕净化工作台

面向运动科学与动作驱动视频生成的 Web 3D 生物力学仿真与对比工作台，集成 **OpenSim 4.6 解剖骨骼** 与 **Meta MHR v1.2 人体蒙皮模型** 双引擎并排渲染、无标记动捕数学去抖滤波及 3D 驱动写实视频录制管线。

## 核心特性

- **双引擎实时并排对比**：基于 React + TypeScript + Three.js，支持 OpenSim 解剖骨骼与 Meta MHR 127 关节人体蒙皮同步播放、视角联动与临床风险姿态调节。
- **无标记动捕信号数学净化**：`scripts/build_opensim_assets.py` 与 `scripts/build_mhr_assets.py` 引入 7 点中值去毛刺 + 5.0 Hz 零相位 Butterworth 低通滤波、奇异区收敛及全关节四元数半球连续性修复（`dot >= 0`），显著消除动作突变（`78.4° → 6.7°`）、质心抖动（`30.5 mm → 8.1 mm`）与膝极翻转（`155.2°`）。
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
