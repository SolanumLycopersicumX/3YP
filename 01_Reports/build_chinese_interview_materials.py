#!/usr/bin/env python3
"""Build Chinese interview materials from the final project presentation.

Outputs are job-focused Chinese versions for the SicLink BCI algorithm
engineer interview. English originals are left untouched.
"""

from __future__ import annotations

import html
import re
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "01_Reports"

SRC_PPTX = REPORTS / "final_project_presentation_11314389.pptx"
OUT_PPTX = REPORTS / "final_project_presentation_11314389_CN_interview.pptx"
OUT_PRESENTATION_PDF = OUT_PPTX.with_suffix(".pdf")
OUT_NOTES = REPORTS / "final_project_presentation_11314389_CN_interview_notes.md"
OUT_SPEAKER_TEX = REPORTS / "final_project_presentation_speaker_slides_11314389_CN_interview.tex"
OUT_QA_TEX = REPORTS / "final_project_presentation_speech_and_qa_11314389_CN_interview.tex"
OUT_SPEAKER_PDF = OUT_SPEAKER_TEX.with_suffix(".pdf")
OUT_QA_PDF = OUT_QA_TEX.with_suffix(".pdf")
SOFFICE_HELPER = ROOT / ".agent" / "skills" / "pptx" / "scripts" / "office" / "soffice.py"


@dataclass(frozen=True)
class SlideScript:
    number: int
    title: str
    timing: str
    script: str
    asked: str


PPT_REPLACEMENTS = {
    "A Brain-Computer Interface Control": "面向脑机接口的闭环控制系统",
    "System Design Based on Deep Learning": "基于深度学习与强化学习",
    "Third Year Individual Project Final Presentation": "脑机接口算法工程师面试项目介绍",
    "Zheng Xu | Student ID: 11314389 | Supervisor: Alex Casson": "徐正 | 运动想象 EEG 解码与机械臂控制项目",
    "May 2026": "2026 年 5 月",
    "Objective of This Presentation": "本次介绍重点",
    "Why MI-BCI robotic control is difficult": "MI-BCI 机械臂控制的核心难点",
    "Which datasets and methods were selected": "数据集、方法与实验设计",
    "How the EEGTransformer decoder works": "EEGTransformer 表征学习与解码",
    "How channel reduction supports OpenBCI": "8 通道 OpenBCI 部署取舍",
    "How DQN closes the control loop": "DQN 如何完成闭环纠错",
    "What the results, limits, and next steps show": "结果、边界与下一步",
    "Main message: the contribution is an integrated decoder -> controller -> deployment-oriented pipeline.": "主线：神经电生理信号表征 -> 迁移微调 -> 闭环控制 -> 部署接口",
    "Project Aim and Problem": "项目目标与问题定义",
    "Project aim": "项目目标",
    "Translate motor-imagery EEG into robotic arm commands using deep learning and reinforcement learning.": "用深度学习和强化学习，将运动想象 EEG 转换为稳定的机械臂控制指令。",
    "Non-stationary EEG": "EEG 非平稳性",
    "Different users and sessions shift the signal distribution.": "不同被试、会话和电极状态会造成分布漂移。",
    "Open-loop fragility": "开环控制脆弱",
    "A single misclassified epoch can push the arm in the wrong direction.": "单次分类错误可能直接变成错误动作。",
    "Deployment gap": "部署落差",
    "High-density 64-channel studies do not map cleanly to low-cost hardware.": "高密度实验室系统难直接迁移到低通道硬件。",
    "The project therefore evaluates an offline/simulated perception -> decision -> action loop, not classification accuracy alone.": "因此，本项目评估的是感知 -> 决策 -> 执行闭环，不只是单一离线分类精度。",
    "Background: Motor-Imagery BCI": "背景：运动想象脑机接口",
    "EEG": "EEG 信号",
    "Scalp electrodes record microvolt brain activity": "头皮电极记录微伏级脑电活动",
    "Motor imagery": "运动想象",
    "Labels depend on dataset; imagined movement becomes command evidence": "想象动作形成控制意图证据",
    "Mu/Beta rhythms": "Mu/Beta 节律",
    "8-30 Hz activity over sensorimotor cortex changes": "感觉运动皮层 8-30 Hz 活动变化",
    "Robot command": "机械臂指令",
    "Predicted intention becomes a directional control cue": "预测意图作为方向控制线索",
    "Why motor imagery?": "为什么选择 MI?",
    "It requires no external stimulus and supports voluntary assistive control, but single-trial EEG is noisy and user-dependent.": "无需外部刺激，适合主动辅助控制；但单试次 EEG 噪声大、个体差异明显。",
    "Control challenge": "控制挑战",
    "A robot must recover from wrong cues over time, so the controller must be closed-loop rather than a fixed label-to-action map.": "控制器必须随反馈纠错，不能固定执行每个分类标签。",
    "Literature Review: Method Gap": "相关工作：方法缺口",
    "CSP / FBCSP": "CSP / FBCSP",
    "Interpretable spatial filters": "可解释空间滤波",
    "Sensitive to covariance drift": "对协方差漂移敏感",
    "EEGNet / CNNs": "EEGNet / CNN",
    "Learn compact spatial-temporal filters": "学习紧凑时空特征",
    "Mostly independent single-trial decisions": "多为独立单试次决策",
    "EEG-Conformer / ATCNet": "EEG-Conformer / ATCNet",
    "Stronger CNN-attention decoders": "更强 CNN-Attention 解码器",
    "Classifier output still treated as endpoint": "分类输出仍常被视为终点",
    "RL for EEG": "EEG 中的 RL",
    "Useful for feature selection or adaptation": "可用于特征选择/自适应",
    "Less often used for actuator control": "较少用于执行器闭环控制",
    "Ours on BCI IV-2a": "本项目 BCI IV-2a",
    "Positioning: indicative literature context, not a direct leaderboard; the main contribution is the closed-loop pipeline.": "定位：不是直接冲排行榜；核心贡献是解码、控制和低通道部署的一体化验证。",
    "Dataset and Method Choice": "数据集与方法选择",
    "22 ch | 4 classes | 9 subjects": "22 通道 | 4 类 | 9 名被试",
    "Standard multi-class benchmark for literature comparison.": "用于多类解码与文献对比。",
    "3 ch | 2 classes | 9 subjects": "3 通道 | 2 类 | 9 名被试",
    "Minimal-channel stress test under strong hardware constraint.": "极低通道压力测试，支撑低通道思路。",
    "64 ch | 4 classes | 109 subjects": "64 通道 | 4 类 | 109 名被试",
    "Large subject pool for cross-subject pre-training and fine-tuning.": "支持跨被试预训练、个体微调和通道压缩。",
    "The datasets are evaluated independently because their montages, class definitions, and published protocols differ.": "三个数据集独立评估，因为通道布局、类别定义和协议不同。",
    "Overall System Architecture": "系统总体架构",
    "Classifier output is noisy DQN evidence; OpenBCI was interface/synthetic-board validated, not live EEG controlled.": "分类器输出是 DQN 的有噪声证据；OpenBCI/BrainFlow 与 SO-101 做了接口验证，尚非真人实时闭环。",
    "Preprocessing and Evidence": "预处理与消融证据",
    "Raw EEG": "原始 EEG",
    "EDF / MAT loading, channel standardisation": "EDF/MAT 加载与通道标准化",
    "8-30 Hz bandpass": "8-30 Hz 带通滤波",
    "Keeps motor-imagery Mu/Beta information": "保留运动想象 Mu/Beta 信息",
    "Epoch + resample": "分段 + 重采样",
    "Fixed input tensor for EEGTransformer": "构造固定长度输入张量",
    "Normalise": "归一化",
    "Training statistics reused on held-out data": "训练集统计量用于测试集",
    "5-subject PhysioNet filter ablation": "5 名 PhysioNet 被试滤波消融",
    "3-subject BCI IV-2a ICA test": "3 名 BCI IV-2a ICA 测试",
    "Resulting choice": "最终取舍",
    "Use a bandpass-only pipeline for the main experiments. ICA is reported as limited-scope evidence, not a universal conclusion.": "主流程采用带通为主；ICA 作为有限范围测试结果报告，不做默认依赖。",
    "EEGTransformer Design": "EEGTransformer 设计",
    "CNN front-end": "CNN 前端",
    "Learns temporal filters and data-driven spatial filters.": "学习时间滤波与数据驱动空间滤波。",
    "Transformer encoder": "Transformer 编码器",
    "Models long-range structure across the MI window.": "建模 MI 窗口内的长程时序结构。",
    "Residual fusion": "残差融合",
    "Combines local EEG features with global context before classification.": "融合局部 EEG 特征与全局上下文。",
    "Main PhysioNet input": "PhysioNet 主输入",
    "After pooling": "池化后",
    "MI command output": "MI 指令输出",
    "Training and Transfer Learning": "训练与迁移学习",
    "Pooled cross-subject PhysioNet": "PhysioNet 跨被试模型",
    "Fine-tuned mean | 10 subjects": "个体微调均值 | 10 人",
    "Gap reduced in fine-tuning eval": "微调评估提升",
    "Interpretation: fine-tuning adapts a transferable MI representation; broader full-cohort validation remains future work.": "解释：预训练学习可迁移 MI 表征，个体微调负责校准；全量队列和在线自适应仍是后续工作。",
    "Classification Results: Useful Decoder, Not SOTA": "分类结果与模型复核",
    "BCI IV-2a | 22 ch | 4 class": "BCI IV-2a | 22 通道 | 4 类",
    "BCI IV-2b | 3 ch | 2 class": "BCI IV-2b | 3 通道 | 2 类",
    "PhysioNet | fine-tuned": "PhysioNet | 个体微调",
    "Classical baseline": "传统基线",
    "Compact CNN family": "轻量 CNN 系列",
    "CNN + Transformer": "CNN + Transformer",
    "73.80%": "78.09%",
    "82.87%": "85.44%",
    "80.5%": "80.5%",
    "Attention temporal CNN": "BCI IV-2a 文献",
    "EEGTransformer (ours)": "改进 CTNet（IV-2a 补测）",
    "Competitive, system-oriented": "本项目 GPU 补测",
    "Literature context: competitive with CNN baselines, below stronger recent attention models; contribution is system integration.": "IV-2a: ATCNet 文献 80.5%，CTNet 78.09%；IV-2b: CTNet 85.44%。PhysioNet 10人4s: CTNet 35.00% > ATCNet 29.44%/26.11%。",
    "OpenBCI-Oriented Channel Reduction": "面向 OpenBCI 的通道压缩",
    "Largest ablation drop": "消融影响最大",
    "OpenBCI-compatible montage": "OpenBCI 兼容导联",
    "Fine-tuned accuracy": "微调精度",
    "Boundary: this is offline evidence for an 8-channel montage; native live OpenBCI validation is future work.": "边界：这是离线 8 通道证据，不等同于原生实时 OpenBCI 人体闭环验证。",
    "Robotic Control and RL Method": "机械臂控制与强化学习方法",
    "Top: physical SO-101 interface frame. Bottom: animated control GIF plays in PPTX; PDF shows a static frame.": "上：SO-101 物理机械臂接口帧。下：PPTX 中动图可播放；PDF 显示静态帧。",
    "State": "状态",
    "End-effector position, target position, distance, optional EEG class + confidence": "末端位置、目标位置、距离，可加入 EEG 类别 + 置信度",
    "Action": "动作",
    "Four discrete directions: left, right, up, down": "四个离散方向：左、右、上、下",
    "Reward": "奖励",
    "Target reaching, distance improvement, step penalty, boundary penalty": "到达目标、距离改善、步数惩罚、边界惩罚",
    "Environment": "环境",
    "PyBullet / planar reaching simplification before richer SO-101 manipulation": "PyBullet/平面到达简化任务，后续扩展 SO-101 操作",
    "Controller role: use the current state to correct transient EEG misclassifications instead of blindly executing each label.": "控制器作用：结合当前状态纠正短时 EEG 误分类，而不是盲目执行每个标签。",
    "RL Results": "强化学习结果",
    "CNN+LSTM final reach rate": "CNN+LSTM 最终到达率",
    "Light Transformer reach rate": "Light Transformer 到达率",
    "2D benchmark reach rate": "2D 基准到达率",
    "Transformer final reward": "Transformer 最终奖励",
    "Under this simulated reaching protocol, the full Transformer scores highest; Light Transformer is a practical trade-off.": "在该仿真到达任务中，全量 Transformer 指标最高；Light Transformer 是更实用的轻量折中。",
    "End-to-End Results": "端到端结果",
    "EEG accuracy on 630 trials": "630 个 EEG trial 精度",
    "EEG-aware reach rate": "加入 EEG 的到达率",
    "State-only reach rate": "仅状态到达率",
    "With EEG state": "加入 EEG 状态",
    "Without EEG state": "不加 EEG 状态",
    "Why control can exceed decoding": "为什么控制可高于解码精度",
    "The DQN does not execute each class label blindly.": "DQN 不盲目执行每个分类标签。",
    "It observes state, target distance, class, and confidence over multiple steps.": "它连续观察状态、目标距离、类别和置信度。",
    "Reward feedback allows wrong directional cues to be corrected.": "奖励反馈允许修正错误方向线索。",
    "What EEG added in this test": "本实验中 EEG 的作用",
    "Final reach rate was similar: 98.7% with EEG vs 99.0% state-only.": "最终到达率接近：98.7% vs 99.0%。",
    "Training was faster with EEG evidence: 668 s vs 1130 s.": "加入 EEG 后训练更快：668 s vs 1130 s。",
    "This supports usefulness, not proof that EEG is essential in the simplified task.": "支持 EEG 有用，但不证明其在简化任务中必不可少。",
    "Main interpretation: closed-loop DQN compensates for imperfect EEG; EEG evidence mainly accelerates learning in this simulation.": "核心解释：闭环 DQN 能补偿不完美 EEG；EEG 证据主要加速仿真训练。",
    "Discussion, Conclusion, and Next Steps": "结论、边界与岗位匹配",
    "What was shown": "已证明的内容",
    "EEGTransformer works competitively: 73.80%, 82.87%, 88.78%": "EEGTransformer 可用：78.09%、85.44%、88.78%",
    "Fine-tuning reduces cross-subject weakness: 56.54% -> 88.78%": "个体微调显著改善跨被试问题：56.54% -> 88.78%",
    "8-channel montage remains usable offline: 72.54%": "8 通道离线仍可用：72.54%",
    "End-to-end simulation: 98.7% EEG-aware, 99.0% state-only": "闭环仿真：EEG-aware 98.7%，state-only 99.0%",
    "What was not shown": "验证边界",
    "No live human-subject EEG control": "未做真人实时 EEG 闭环",
    "BrainFlow was synthetic-board interface validation": "BrainFlow 为 synthetic-board 接口验证",
    "8-channel OpenBCI result is offline, not native live deployment": "8 通道 OpenBCI 是离线结果",
    "4 s online window may be too slow for real-time use": "4 秒窗口对实时性仍偏长",
    "Next steps": "岗位相关下一步",
    "Ethics-approved live-user OpenBCI study": "原生 8 通道实时推理链路",
    "Native real-time 8-channel inference path": "自监督/表征学习预训练",
    "Shorter overlapping windows or asynchronous MI": "短窗口、跨会话、少样本评估",
    "Richer SO-101 manipulation beyond planar reaching": "下游任务闭环验证与性能收益量化",
    "Validation boundary: EEG classification is offline; control is simulated; live human closed-loop testing requires ethical approval.": "面试定位：神经电生理表征、迁移微调、训练评估与闭环控制的一体化工程。",
}


SLIDES = [
    SlideScript(
        1,
        "标题",
        "0:12",
        "您好，我的项目是基于深度学习与强化学习的脑机接口闭环控制系统。它不是单纯的 EEG 分类项目，而是把运动想象 EEG 解码、个体微调、低通道部署和闭环强化学习控制串起来的系统工程。面试里我会把链路讲清楚：EEG epoch 进入分类器，输出类别和置信度，再作为 DQN 状态的一部分，最后输出离散动作去驱动仿真机械臂。",
        "开场先强调系统视角：神经电生理信号表征不是终点，最终目标是稳定下游控制。",
    ),
    SlideScript(
        2,
        "本次介绍重点",
        "0:35",
        "我会按六个问题介绍：第一，MI-BCI 机械臂控制为什么难；第二，数据集和实验设计如何选择；第三，EEGTransformer 如何做时空表征学习；第四，为什么要做面向 OpenBCI 的 8 通道压缩；第五，DQN 如何把有噪声的 EEG 预测放进闭环控制；最后说明结果、边界和下一步如何对齐脑机接口算法岗位。如果面试官追问，我会直接展开参数、输入输出、batch size、epoch 和模块通信。",
        "不要逐条读 PPT，给面试官一条路线图；技术追问可以落到张量维度和模块边界。",
    ),
    SlideScript(
        3,
        "项目目标与问题定义",
        "0:55",
        "项目目标是用深度学习和强化学习把运动想象 EEG 转成机械臂控制指令。难点不只是分类准确率，而是三个连接在一起的问题：EEG 跨人、跨会话非平稳；开环控制会把一次分类错误直接变成错误动作；很多高性能结果依赖 64 通道实验室设备，和真实低通道部署有差距。所以我把它定义为感知、决策、执行一体化的问题。工程接口上，感知模块输出 class id 和 confidence，决策模块接收 5 维或 7 维 state，执行模块接收 action id。",
        "如果被追问最终指标，回答控制成功率和系统稳定性比单点离线准确率更关键。",
    ),
    SlideScript(
        4,
        "背景：运动想象 BCI",
        "0:45",
        "运动想象是用户想象动作但不真正运动。EEG 中主要关注感觉运动皮层的 Mu 和 Beta 节律，通常是 8 到 30 Hz。基础流程是采集 EEG、提取模式、分类想象动作，再映射成控制指令。BCI IV-2a 和 PhysioNet 是 4 类任务，可以对应左手、右手、双手、双脚等想象类别；控制里再把类别作为 noisy evidence，而不是硬编码成唯一动作。问题在于单试次 EEG 噪声很大，所以机械臂不能盲目执行每个标签，而要依赖反馈和纠错。",
        "关键词：MI、Mu/Beta、ERD/ERS、单试次噪声、类别到控制证据、闭环纠错。",
    ),
    SlideScript(
        5,
        "相关工作：方法缺口",
        "0:55",
        "传统 CSP/FBCSP 本质上利用不同运动想象类别的协方差差异学习空间滤波器，所以可解释性强，但对电极位置、跨会话漂移和协方差分布变化比较敏感。EEGNet 或普通 CNN 能用紧凑卷积学习时空特征，参数量较小，适合 EEG 小数据；EEG-Conformer 和 ATCNet 进一步引入 attention、TCN 或多尺度时序建模，离线解码通常更强。但这些方法很多仍停在 trial-level decoding，也就是分类器输出就是终点。EEG 中的 RL 也常用于特征选择、通道选择或自适应分类策略，较少把 noisy EEG evidence 接到机械臂执行器的闭环控制里。我的方法缺口不是宣称分类 SOTA，而是把 EEG 解码、低通道部署和机器人控制放在同一条链路中验证，并让控制器在分类错误后依靠状态反馈恢复。",
        "不要声称分类 SOTA；讲清 CSP/FBCSP、CNN、Conformer/ATCNet、RL 各自做了什么，再落到系统缺口。",
    ),
    SlideScript(
        6,
        "数据集与方法选择",
        "1:00",
        "我选择三个公开 MI 数据集，因为它们覆盖不同部署压力。BCI IV-2a 是 22 通道 4 类标准基准，模型输入是 [B, 1, 22, 1000]；BCI IV-2b 是 3 通道 2 类压力测试，输入是 [B, 1, 3, 1000]；PhysioNet 有 109 名被试和 64 通道，4 秒窗口输入是 [B, 1, 64, 1000]，适合做跨被试预训练、个体微调和通道压缩。没有把所有数据集混起来，是因为通道、类别、采样率和协议差异很大，直接合并会让比较不清楚。",
        "数据集选择是覆盖关键场景，不是追求数量最多；IV-2b 只有两类，因此不用作四方向控制映射。",
    ),
    SlideScript(
        7,
        "系统总体架构",
        "1:00",
        "系统分四步：首先对 EEG 做滤波、分段、归一化，模块输出是 [B, 1, C, 1000] 的 epoch tensor；第二，分类器输出 logits [B, n_classes]、softmax probability、predicted class id 和 confidence；第三，DQN 接收机械臂状态、目标信息以及可选 EEG 证据，基础 state 是 5 维，EEG-aware state 是 7 维；第四，DQN 输出 Q-values [B, action_dim]，再选 action id 驱动仿真环境或软件接口。核心设计是 EEG 类别只是有噪声的观测证据，不是最终动作。",
        "硬件边界要说清楚：BrainFlow/OpenBCI 和 SO-101 做了软件接口验证，不是已完成真人实时闭环；模块通信就是 tensor、类别/置信度、state vector、action id。",
    ),
    SlideScript(
        8,
        "预处理与消融证据",
        "1:00",
        "最终预处理方案刻意保持简单：标准加载、8 到 30 Hz 带通滤波、按 trial 或滑窗分段、重采样到固定长度、只用训练集统计量归一化，避免把验证或测试分布泄漏进训练。消融结果支持这个选择：带通滤波在 5 名 PhysioNet 被试微调测试中平均提升 18.44 个百分点；ICA 在 3 名 BCI IV-2a 被试上平均只提升 1.51 个百分点，并且不稳定。因此我把 ICA 作为测试结果报告，但主流程不依赖它。",
        "表述边界：ICA 在本项目有限测试中收益不稳定，不是说 ICA 对所有 EEG 场景都没用。",
    ),
    SlideScript(
        9,
        "EEGTransformer 设计",
        "0:50",
        "EEGTransformer 结合了两种归纳偏置。CNN 前端学习局部时间滤波和跨电极的空间滤波，适合 EEG 信号；Transformer 编码器建模运动想象 trial 内较长时间范围的关系，例如 cue 后活动、持续 ERD 以及恢复过程。在主 PhysioNet 配置中，输入是 64 通道乘 1000 采样点，经过池化后变成 15 个 token，再做 4 类分类。输出不是直接给机械臂，而是先形成 logits 和概率分布，后续只传 class id 与 confidence 给 DQN。",
        "CNN 负责空间和局部时序结构，Transformer 负责 trial 内长程上下文；面试可补充输入 [B,1,C,1000]、输出 [B,n_classes]。",
    ),
    SlideScript(
        10,
        "训练与迁移学习",
        "0:50",
        "跨被试泛化是 EEG 的关键弱点。PhysioNet 跨被试 pooled 模型精度是 56.54%，说明单一通用模型不能完全解决个体差异；个体微调后平均达到 88.78%。答辩后我还把训练窗口和模型选择做成可配置：窗口可以通过 tmin、tmax、target-samples 控制，early stopping 可以按 val_loss、val_acc 或 val_kappa 选择，并保留 best-loss、best-acc、best-kappa 和 last checkpoint。补测里 BCI IV-2a/2b 用 batch size 64、100 epochs、lr 0.001；PhysioNet 10-subject sanity run 用 batch size 128、100 epochs、patience 30、lr 0.0005。在 10-subject 4s sanity run 中，默认 val_loss 选择得到 33.33%，而 val_acc monitor 选择得到 35.00%。",
        "可对齐岗位里的预训练与下游迁移：监督预训练加个体微调；训练工程上强调可复现、可追溯、metric-aligned model selection。epoch 是上限，best checkpoint 由验证集指标选择。",
    ),
    SlideScript(
        11,
        "分类结果与模型复核",
        "1:00",
        "我重新补测了当前 CTNet/EEGTransformer 在 BCI IV-2a 和 IV-2b 上的结果：IV-2a 是 78.09% ± 7.20%，比原报告中的 73.80% 更高；IV-2b 是 85.44% ± 9.45%，也高于旧材料中的 82.87%。ATCNet 文献结果 80.5% 是 IV-2a，因此可以和我的 IV-2a 78.09% 放在同一数据集语境下讨论，但它仍比我的补测结果高 2.41 个百分点，所以我不会声称 IV-2a SOTA。PhysioNet 10-subject 4s sanity run 中，CTNet 在 val_acc monitor 下达到 35.00%，高于 ATCNet baseline 的 29.44%/26.11%。这里的关键是把数据集、窗口、被试数和 model-selection metric 分清楚，避免把不同协议结果混成一个排行榜。",
        "被挑战时的最好回答：IV-2a 上 ATCNet 文献 80.5%，当前 CTNet 补测 78.09%，说明 CTNet 接近但没有超过 ATCNet；PhysioNet 10人4秒 sanity run 中 CTNet 35.00% 高于 ATCNet 29.44%/26.11%，说明我保留 CTNet 是实验驱动的模型选择。",
    ),
    SlideScript(
        12,
        "面向 OpenBCI 的通道压缩",
        "1:00",
        "通道压缩研究回答的是：64 通道实验室导联能否向 8 通道 OpenBCI 兼容配置迁移。最终通道是 C3、C4、FC3、FC4、CP3、CP4、Cz 和 FCz。压缩后的模型输入从 [B, 1, 64, 1000] 变成 [B, 1, 8, 1000]，下游分类头仍输出 4 类 logits。其中 C3 特别重要，这符合左侧感觉运动皮层与右手运动想象相关的神经生理解释。微调后 8 通道达到 72.54%，支持离线可行性，但不证明实时 OpenBCI 控制已经完成。",
        "边界：这是 offline 8-channel evidence，不是 native live hardware validation。",
    ),
    SlideScript(
        13,
        "机械臂控制与强化学习方法",
        "1:00",
        "控制器被建模成 DQN 问题。基础状态是 5 维：[y, z, target_y, target_z, distance]；EEG 增强版本是 7 维，在后面加入 eeg_pred 和 confidence。动作是左、右、上、下四个离散方向；在 smooth trajectory 版本中也测试过 8 方向动作和长度 10 的动作序列。DQN 的输出是每个动作的 Q-value，形状是 [B, action_dim]。奖励综合了到达目标、距离改善、步数成本以及边界或不稳定运动惩罚。这样控制器学习的是纠错策略，而不是直接执行每个 EEG 分类结果。",
        "定量 RL 结果来自仿真到达任务，不是实体真人 EEG 闭环；要能背出 state 5/7 维、action 4/8 维、Q-value 输出。",
    ),
    SlideScript(
        14,
        "强化学习结果",
        "1:00",
        "我在同一个 2D reaching 协议下比较了三种 DQN 架构。CNN+LSTM 最终到达率是 97%，Light Transformer 是 99%，完整 Transformer DQN 达到 100%，最终 reward 最高，为 10.39。RL 训练中常用 batch size 64，从 replay buffer 采样 transition，discount factor gamma 取 0.99，soft target update tau 取 0.005。我的解读是 Transformer 风格的序列策略能学到很强的到达行为；但从部署角度，Light Transformer 很有吸引力，因为它用更低复杂度接近相同到达率。",
        "完整 Transformer 是最好结果，Light Transformer 是工程折中；RL batch 是 replay mini-batch，不是 EEG trial batch。",
    ),
    SlideScript(
        15,
        "端到端结果",
        "1:00",
        "这是最核心结果。EEGTransformer 在 630 个 PhysioNet trial 上分类精度为 82.22%。在控制闭环里，加入 EEG 证据的 DQN 到达率是 98.7%，仅状态 DQN 是 99.0%。这说明控制成功率不被瞬时 EEG 精度直接封顶，因为 DQN 可以跨步恢复。模块通信上，分类器每个控制步只给 DQN 两个额外量：预测类别 eeg_pred 和 softmax 最大值 confidence；DQN 仍然必须结合当前末端位置、目标位置和距离做序列决策。EEG 证据主要体现在加速训练：加入 EEG 是 668 秒，不加入是 1130 秒。因此准确结论是 EEG 提供了有用学习信号，而不是在这个简化任务里证明 EEG 必不可少。",
        "这一页容易被问，要精确区分训练速度和最终到达率；EEG 传的是 evidence，不是 actuator command。",
    ),
    SlideScript(
        16,
        "结论、边界与岗位匹配",
        "1:00",
        "总结一下，这个项目展示了一个可行的 MI-BCI 系统链路：EEGTransformer 解码器、个体微调、离线 8 通道压缩，以及仿真闭环 DQN 控制。答辩后我补做了 ATCNet 对照、当前 CTNet 补测、训练窗口参数化、monitor-based early stopping 和实时重叠滑窗接口。边界同样重要：EEG 分类是离线数据，控制是仿真，BrainFlow 是 synthetic-board 测试，没有伦理审批所以未做真人 OpenBCI 闭环。和岗位匹配的部分是神经电生理表征学习、训练评估管线、下游迁移和闭环任务验证。",
        "结尾体现技术自信，同时诚实说明验证边界；参数、vector 维度和模块通信放到下一页速查。",
    ),
    SlideScript(
        17,
        "面试追问速查：参数与接口",
        "1:00",
        "这一页专门回答面试里常见的细节追问。模型输入方面，EEG epoch tensor 是 [B,1,C,1000]，C 根据数据集不同分别是 22、3、64 或离线压缩后的 8；分类器输出 logits/probs [B,n_classes]，再取 predicted class 和 confidence 两个量传给控制器。控制方面，基础 DQN state 是 5 维 [y,z,target_y,target_z,distance]，EEG-aware state 是 7 维，action 是 4 个离散方向，smooth 版本测试过 8 方向动作。训练方面，BCI IV-2a/2b 补测用 batch size 64、100 epochs、lr 0.001；PhysioNet 10-subject sanity run 用 batch size 128、100 epochs、patience 30、lr 0.0005；RL replay batch size 64，gamma 0.99，tau 0.005。epoch 是训练上限，最终汇报与任务目标一致的 best checkpoint。模块通信可以概括为：preprocess 传 epoch tensor，classifier 传 class/confidence，DQN 传 action id 或 Q-values，执行接口再把 action 转成 dy/dz、速度、SDK 或串口命令。",
        "这一页不要塞进结论页；作为追问速查页，先讲维度，再讲传输内容，最后讲 early stopping 取舍。",
    ),
]


CHEATSHEET_PPT_TEXTS = [
    "面试追问速查：参数与接口",
    "模型输入输出",
    "EEG 输入：[B,1,C,1000]（C=22/3/64/8）",
    "分类输出：logits/probs [B,n_classes]",
    "传给 DQN：pred + confidence 两个标量",
    "DQN 输出：Q-values [B,action_dim]",
    "训练参数",
    "BCI IV-2a/2b：batch 64，100 epochs，lr 0.001",
    "PhysioNet 10 人 sanity：batch 128，100 epochs，patience 30",
    "RL：replay batch 64，gamma 0.99，tau 0.005",
    "epoch 是上限，汇报 best checkpoint",
    "模块间传输",
    "预处理 -> epoch tensor",
    "分类器 -> class id + confidence",
    "DQN -> action id / Q-values",
    "执行接口 -> dy/dz、速度、SDK/串口命令",
    "回答原则：先讲张量维度，再讲模块边界，最后说明验证边界。",
    "17 / 17",
]


CHEATSHEET_SPEAKER_ROWS = [
    ("输入张量", "EEG epoch: [B,1,C,1000]；C=22(IV-2a)、3(IV-2b)、64(PhysioNet)、8(OpenBCI 兼容离线压缩)。"),
    ("分类输出", "logits/probs: [B,n_classes]；传给 DQN 的是 predicted class / class id + confidence。"),
    ("控制向量", "base state 5 维：[y,z,target_y,target_z,distance]；EEG-aware state 7 维；DQN 输出 Q-values [B,action_dim]。"),
    ("动作空间", "基础控制为 4 个离散方向：left/right/up/down；smooth trajectory 版本测试过 8 方向动作。"),
    ("训练参数", "BCI IV-2a/2b: batch 64, 100 epochs, lr 0.001；PhysioNet 10-sub sanity: batch 128, 100 epochs, patience 30, lr 0.0005；RL replay batch 64, gamma 0.99, tau 0.005。"),
    ("Epoch/早停", "epoch 是训练上限；最终汇报与任务目标一致的 best checkpoint。分类精度优先看 val_acc/val_kappa；也保留 best-loss 和 last checkpoint 做复核。"),
    ("模块通信", "preprocess -> epoch tensor；classifier -> class/confidence；DQN -> action id / Q-values；执行接口 -> dy/dz、速度、SDK 或串口命令。"),
    ("验证边界", "EEG 分类是离线数据，控制是仿真，BrainFlow 是 synthetic-board 接口验证；未做真人 OpenBCI 实时闭环。"),
]


DETAIL_QA = [
    ("什么叫 integrated pipeline?", "意思是 EEG 解码、DQN 控制、通道压缩和硬件接口不是分开展示，而是在同一条系统链路里验证；分类不是终点，下游控制才是最终任务。"),
    ("为什么开环控制脆弱?", "因为错误 EEG 类别会直接映射成错误动作。闭环控制能利用状态反馈从短时错误中恢复。"),
    ("为什么使用 8 到 30 Hz?", "运动想象与感觉运动皮层的 Mu 和 Beta 节律强相关，这个频段覆盖主要 ERD/ERS 信息。"),
    ("你的分类器是不是 SOTA?", "不是。重新补测后，当前 CTNet/EEGTransformer 在 BCI IV-2a 上是 78.09% ± 7.20%，比原报告 73.80% 高，但仍低于 ATCNet 文献 80.5%。所以我会说它有竞争力，足够支撑系统研究，但不会包装成 IV-2a 排行榜第一。"),
    ("为什么强调 ATCNet baseline?", "因为 ATCNet 是很强的现代 EEG attention/TCN 架构，面试官可能会问为什么不用它。现在可以分两层回答：在 IV-2a 上，ATCNet 文献 80.5%，当前 CTNet 补测 78.09%，接近但没有超过；在我的 PhysioNet 10-subject 4 秒 sanity 设置下，CTNet 是 35.00%，高于 ATCNet baseline 的 29.44%/26.11%。"),
    ("ATCNet 论文里很强，为什么你这里不强?", "要分开说。ATCNet 文献 80.5% 是 BCI IV-2a 协议结果；我用当前 CTNet 补测同一 IV-2a 数据集，结果是 78.09% ± 7.20%，低 2.41 个百分点。PhysioNet 上的 35.00% vs 29.44%/26.11% 是我补做的 10-subject 4 秒 sanity check，只能说明在我的 PhysioNet 预处理和工程链路中，ATCNet baseline 没有超过 CTNet。"),
    ("为什么改 early stopping?", "因为 early stopping 是模型选择规则，不是绝对正确。原来按 validation loss 选模型，在 PhysioNet 10-subject 4 秒 sanity run 中得到 33.33%；改成 --monitor val_acc 后选到 35.00%。所以我把脚本改成可选 val_loss、val_acc、val_kappa，并保存 best-loss、best-acc、best-kappa 和 last checkpoint。"),
    ("为什么选这些数据集而不是更多?", "它们开放、MI 相关、可比较，并覆盖通道数、类别难度和被试规模。更多数据集会增加协议差异，反而让问题不清晰。"),
    ("为什么不把所有数据集合并训练?", "不同数据集通道、类别、采样率、被试和实验协议不同，直接合并会造成不公平和难解释的结果。"),
    ("为什么 IV-2b 不用于四方向控制?", "IV-2b 只有两类，而控制映射需要四个方向。它更适合作为低通道二分类压力测试。"),
    ("为什么 EEG 类别不是最终动作?", "因为分类器有噪声。DQN 把类别和置信度当作证据，再结合机械臂状态和目标反馈决策。"),
    ("关键 vector 维度是什么?", "EEG 分类输入通常是 [B,1,C,1000]：BCI IV-2a 的 C=22，BCI IV-2b 的 C=3，PhysioNet 的 C=64，OpenBCI 兼容离线压缩的 C=8。分类器输出 logits/probs 是 [B,n_classes]，predicted class 和 confidence 可以看作每个样本两个标量。RL 基础 state 是 5 维 [y,z,target_y,target_z,distance]，EEG-aware state 是 7 维，动作是 4 维离散方向；smooth 版本测试过 8 维动作集合。"),
    ("模块之间具体传什么?", "预处理模块传标准化后的 EEG epoch tensor；分类模块传 logits/probability、class id 和 confidence，其中真正进入 DQN 的通常是 class id 与 confidence；DQN 模块传 action id 或 Q-values；仿真/执行模块接收 action id 后更新末端位置，或在接口层转成 dy/dz、速度指令、串口指令或机械臂 SDK 命令。"),
    ("分类器输出如何变成机械臂动作?", "不是直接把 left/right 等类别硬映射成动作，而是把类别和置信度拼进 state vector。DQN 再结合末端位置、目标位置和距离输出 Q-values，选择最大 Q-value 对应的动作。这样一次 EEG 分类错误不会直接决定整段轨迹。"),
    ("batch size 怎么选?", "BCI IV-2a/2b 补测使用 batch size 64，主要是 EEG trial 数量较小、显存压力低，同时保持梯度估计稳定；PhysioNet 10-subject sanity run 使用 batch size 128，因为样本更多且输入规整；RL 的 batch size 64 是从 replay buffer 采样 transition，含义不同于 EEG trial batch。"),
    ("epoch 和 early stopping 怎么取舍?", "epoch 是训练上限，不等于一定采用最后一轮。早停如果只看 val_loss，可能选到校准更好但 accuracy 较低的模型；如果面试或任务目标是分类正确率，可以用 val_acc 或 val_kappa 选 best checkpoint，同时保留 last checkpoint 做 sanity check。我的做法是把 monitor 参数化，并报告与任务目标一致的 checkpoint，而不是绝对相信某一种 early stopping。"),
    ("为什么不默认用 ICA?", "在本项目有限测试中，ICA 平均增益小且不稳定，有时降低精度，所以主流程选择更稳定的 bandpass-only。"),
    ("为什么 CNN 加 Transformer?", "CNN 提供 EEG 空间和局部时序归纳偏置，Transformer 负责 trial 内较长时序依赖。"),
    ("56.54% 到 88.78% 说明什么?", "说明跨被试泛化确实难，但 pooled 表征经过个体微调后可以有效适配。"),
    ("三个分类数字如何理解?", "78.09%、85.44%、88.78% 分别来自不同协议，说明解码器在互补设置中可用，不是一个统一排行榜。"),
    ("最终 8 通道是哪几个?", "C3、C4、FC3、FC4、CP3、CP4、Cz、FCz。"),
    ("为什么 C3 重要?", "C3 位于左侧感觉运动皮层附近，对右手运动想象信息较敏感；在消融中移除 C3 造成最大下降。"),
    ("DQN 的 state/action/reward 是什么?", "状态是机械臂位置、目标、距离，可选 EEG 类别和置信度；动作是四方向；奖励鼓励到达和距离改善，惩罚低效或越界运动。"),
    ("哪个 DQN 架构最好?", "完整 Transformer DQN 到达率 100%、reward 最高；Light Transformer 是更轻量的部署折中。"),
    ("为什么 82.22% EEG 精度还能得到约 99% 到达率?", "因为 DQN 是闭环序列决策，一次错误类别不会必然导致任务失败，后续状态反馈可以纠正。"),
    ("EEG 对 DQN 是否真的有帮助?", "有，但主要体现在训练速度：加入 EEG 后 668 秒，不加入 1130 秒；最终到达率接近。"),
    ("哪些内容没有验证?", "没有做真人 OpenBCI 在线闭环。项目使用离线公开 EEG、PyBullet 仿真和 BrainFlow synthetic-board 接口验证。"),
]


REFLECTIVE_QA = [
    ("项目最难的部分是什么?", "最难的是把有噪声的 EEG 解码和序列控制连接起来。MI 预测不是干净命令，而是带延迟和不确定性的观测，所以需要决定如何把类别与置信度传给 DQN，并设计奖励让控制器能纠错。"),
    ("项目最强的部分是什么?", "最强的是系统级集成和实验驱动的模型取舍。端到端结果说明闭环很重要：EEG 分类不完美时，控制器仍能通过反馈保持高控制成功率。补做 ATCNet baseline、CTNet 补测和 monitor-based checkpoint 选择也说明我不是盲目堆新模型，而是根据任务证据改进训练评估。"),
    ("项目最弱的部分是什么?", "最弱的是 EEG 解码任务和简化控制 benchmark 之间仍有 gap。下一步需要原生实时状态表示、更短窗口、更紧密的 MI 证据到动作决策接口。"),
    ("你最不该过度相信哪个结果?", "8 通道结果需要谨慎，因为它是从 64 通道数据做的子集研究，不是原生 8 通道采集。真实电极阻抗、佩戴位置和伪迹会影响性能。"),
    ("如果继续做，你下一步做什么?", "做原生 8 通道实时推理路径，测试短窗口和重叠窗口，加入 confidence rejection，并评估 EEG 异步输入时 DQN 是否仍有收益。"),
    ("如果重做项目，你会改变什么?", "我会更早把部署约束放进实验设计：更早训练原生 8 通道模型，更早定义控制状态接口，并从一开始记录 latency、confidence calibration 和复现实验。"),
    ("最大 overclaim 风险是什么?", "把不同阶段指标混成一个结论。分类精度、通道压缩精度、DQN 到达率和训练速度回答的是不同问题，必须分别解释。"),
    ("一句话总结?", "这个项目证明了 EEGTransformer 解码、个体适配、OpenBCI 方向通道压缩和 DQN 闭环控制可以组成可行的 MI-BCI 机器人控制管线。"),
]


JOB_QA = [
    ("这个项目和岗位的神经电生理表征学习如何对应?", "EEGTransformer 的输入就是多通道神经电生理时序数据；CNN 学局部时空模式，Transformer 学 trial 内长程依赖，微调实验验证了表征迁移能力。"),
    ("你做过自监督预训练吗?", "这个项目主要是监督跨被试预训练加个体微调，还没有做自监督。我理解岗位需要的下一步可以是 masked time-series modeling、contrastive learning 或跨会话一致性学习，用无标签长时程数据预训练基础表征。"),
    ("如何建设大规模可复现训练管线?", "我会把数据规范、预处理配置、模型配置、随机种子、训练日志、评估脚本和结果表全部版本化。这个项目里我已经把训练窗口 tmin/tmax/target-samples 参数化，并把 early stopping 做成 val_loss/val_acc/val_kappa monitor 选择，同时保存多个 checkpoint，避免只靠单一 loss 曲线做结论。"),
    ("你如何理解下游迁移和少样本学习?", "BCI 新用户和新会话差异大，所以基础模型要先学习通用神经表征，再用少量标注或校准数据快速适配。我的 PhysioNet 56.54% 到 88.78% 就是这种思路的监督版本。"),
    ("你能处理植入式或 spike 数据吗?", "我目前项目主要是非侵入式 EEG；但核心流程，包括多通道时序预处理、窗口化、表征学习、下游解码和评估闭环，可以迁移到 spike/LFP。需要补齐 SpikeInterface、Intan/Neuro 数据格式和 spike sorting 相关工具链。"),
    ("你为什么适合脑机接口算法工程师?", "我有 EEG 数据处理、PyTorch 模型训练、Transformer 时序建模、迁移微调、强化学习控制、仿真验证和接口联调经验。这个岗位要的不是单一模型，而是从神经数据到下游任务收益的完整工程链路，这正是我项目里重点做的部分。"),
]


def pptx_xml_text(text: str) -> str:
    return html.escape(text, quote=False)


def build_cn_pptx() -> None:
    font = "Noto Sans CJK SC"
    total_slides = len(SLIDES)
    new_slide_rid = "rId21"

    def replace_text_nodes(xml: str) -> str:
        def repl(match: re.Match[str]) -> str:
            start, value, end = match.groups()
            raw = html.unescape(value)
            translated = PPT_REPLACEMENTS.get(raw, raw)
            page_marker = re.fullmatch(r"(\d+)\s*/\s*16", translated)
            if page_marker:
                translated = f"{page_marker.group(1)} / {total_slides}"
            return f"{start}{pptx_xml_text(translated)}{end}"

        return re.sub(r"(<a:t(?:\s+[^>]*)?>)(.*?)(</a:t>)", repl, xml, flags=re.DOTALL)

    def replace_text_nodes_by_order(xml: str, replacements: list[str]) -> str:
        index = 0

        def repl(match: re.Match[str]) -> str:
            nonlocal index
            start, _value, end = match.groups()
            if index >= len(replacements):
                return match.group(0)
            new_value = replacements[index]
            index += 1
            return f"{start}{pptx_xml_text(new_value)}{end}"

        updated = re.sub(r"(<a:t(?:\s+[^>]*)?>)(.*?)(</a:t>)", repl, xml, flags=re.DOTALL)
        if index != len(replacements):
            raise ValueError(f"Expected to replace {len(replacements)} text nodes, replaced {index}")
        return updated

    def replace_last_text_value(xml: str, old: str, new: str) -> str:
        token = f"<a:t>{pptx_xml_text(old)}</a:t>"
        idx = xml.rfind(token)
        if idx == -1:
            raise ValueError(f"Could not find text value {old!r} in slide XML")
        return xml[:idx] + f"<a:t>{pptx_xml_text(new)}</a:t>" + xml[idx + len(token) :]

    def add_extra_slide_to_presentation_xml(xml: str) -> str:
        new_entry = f'<p:sldId id="272" r:id="{new_slide_rid}"/>'
        if new_entry in xml:
            return xml
        return xml.replace("</p:sldIdLst>", f"{new_entry}</p:sldIdLst>")

    def add_extra_slide_relationship(xml: str) -> str:
        new_entry = (
            f'<Relationship Id="{new_slide_rid}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
            'Target="slides/slide17.xml"/>'
        )
        if 'Target="slides/slide17.xml"' in xml:
            return xml
        return xml.replace("</Relationships>", f"{new_entry}</Relationships>")

    def add_extra_slide_content_type(xml: str) -> str:
        new_entry = (
            '<Override PartName="/ppt/slides/slide17.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        )
        if '/ppt/slides/slide17.xml' in xml:
            return xml
        return xml.replace("</Types>", f"{new_entry}</Types>")

    slide16_xml: str | None = None
    slide16_rels: bytes | None = None

    with zipfile.ZipFile(SRC_PPTX, "r") as zin, zipfile.ZipFile(OUT_PPTX, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith(".xml"):
                try:
                    text = data.decode("utf-8")
                except UnicodeDecodeError:
                    zout.writestr(item, data)
                    continue

                if item.filename.startswith(("ppt/slides/", "docProps/")):
                    if item.filename.startswith("ppt/slides/"):
                        text = replace_text_nodes(text)
                        if item.filename == "ppt/slides/slide16.xml":
                            slide16_xml = text
                    text = text.replace('lang="en-US"', 'lang="zh-CN"')
                    text = text.replace(
                        '<a:latin typeface="Arial"/><a:cs typeface="Arial"/>',
                        f'<a:latin typeface="Arial"/><a:ea typeface="{font}"/><a:cs typeface="{font}"/>',
                    )
                    text = text.replace("<Slides>16</Slides>", f"<Slides>{total_slides}</Slides>")
                    text = text.replace(
                        '<dc:title>A Brain-Computer Interface Control System Design Based on Deep Learning</dc:title>',
                        '<dc:title>面向脑机接口的闭环控制系统：基于深度学习与强化学习</dc:title>',
                    )
                    text = text.replace('<dc:creator>Zheng Xu</dc:creator>', '<dc:creator>徐正</dc:creator>')
                    text = text.replace('<cp:lastModifiedBy>Zheng Xu</cp:lastModifiedBy>', '<cp:lastModifiedBy>徐正</cp:lastModifiedBy>')
                    text = text.replace(
                        '<vt:lpstr>A Brain-Computer Interface Control System Design Based on Deep Learning</vt:lpstr>',
                        '<vt:lpstr>面向脑机接口的闭环控制系统：中文面试版</vt:lpstr>',
                    )
                if item.filename == "ppt/presentation.xml":
                    text = add_extra_slide_to_presentation_xml(text)
                if item.filename == "[Content_Types].xml":
                    text = add_extra_slide_content_type(text)
                zout.writestr(item, text.encode("utf-8"))
            else:
                if item.filename == "ppt/_rels/presentation.xml.rels":
                    text = data.decode("utf-8")
                    text = add_extra_slide_relationship(text)
                    zout.writestr(item, text.encode("utf-8"))
                else:
                    if item.filename == "ppt/slides/_rels/slide16.xml.rels":
                        slide16_rels = data
                    zout.writestr(item, data)

        if slide16_xml is None:
            raise ValueError("Could not find slide16.xml to clone for the interview cheatsheet")
        slide17_xml = replace_text_nodes_by_order(slide16_xml, CHEATSHEET_PPT_TEXTS)
        zout.writestr("ppt/slides/slide17.xml", slide17_xml.encode("utf-8"))
        if slide16_rels is not None:
            zout.writestr("ppt/slides/_rels/slide17.xml.rels", slide16_rels)


def latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def tex_preamble(document_class: str) -> str:
    if document_class == "beamer":
        return r"""\documentclass[aspectratio=169,10pt]{beamer}
\usepackage{fontspec}
\usepackage{xeCJK}
\usepackage{xcolor}
\usepackage{ragged2e}
\usepackage{array}
\setmainfont{Noto Sans CJK SC}
\setsansfont{Noto Sans CJK SC}
\setCJKmainfont{Noto Sans CJK SC}
\setCJKsansfont{Noto Sans CJK SC}
\definecolor{uomPurple}{HTML}{660099}
\definecolor{textDark}{HTML}{222222}
\definecolor{panelGrey}{HTML}{F7F7F7}
\definecolor{noteCream}{HTML}{FFF7D6}
\setbeamertemplate{navigation symbols}{}
\setbeamertemplate{footline}{}
\setbeamercolor{normal text}{fg=textDark,bg=white}
\begin{document}
"""
    return r"""\documentclass[11pt]{article}
\usepackage[a4paper,margin=17mm]{geometry}
\usepackage{fontspec}
\usepackage{xeCJK}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{longtable}
\usepackage{hyperref}
\setmainfont{Noto Sans CJK SC}
\setCJKmainfont{Noto Sans CJK SC}
\hypersetup{colorlinks=true,linkcolor=black,urlcolor=blue}
\definecolor{uomPurple}{HTML}{660099}
\definecolor{lightPanel}{HTML}{F7F7F7}
\definecolor{warnPanel}{HTML}{FFF7D6}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlist[itemize]{leftmargin=*,itemsep=2pt,topsep=2pt}
\begin{document}
"""


def build_speaker_tex() -> None:
    parts = [tex_preamble("beamer")]
    for slide in SLIDES:
        title = latex_escape(f"第 {slide.number} 页：{slide.title}")
        timing = latex_escape(f"目标：{slide.timing}")
        script = latex_escape(slide.script)
        asked = latex_escape(slide.asked)
        if slide.number == 17:
            rows = []
            for label, value in CHEATSHEET_SPEAKER_ROWS:
                rows.append(
                    rf"\textbf{{\color{{uomPurple}}{latex_escape(label)}}} & {latex_escape(value)} \\"
                )
            table_rows = "\n".join(rows)
            parts.append(
                rf"""\begin{{frame}}[plain]
\vspace*{{0.14cm}}
\begin{{columns}}[T,totalwidth=\textwidth]
\begin{{column}}{{0.72\textwidth}}
{{\fontsize{{16}}{{18}}\selectfont\bfseries {title}}}
\end{{column}}
\begin{{column}}{{0.25\textwidth}}
\raggedleft
\colorbox{{noteCream}}{{\parbox{{0.88\linewidth}}{{\centering\bfseries {timing}}}}}
\end{{column}}
\end{{columns}}
\vspace{{0.08cm}}
{{\color{{uomPurple}}\rule{{\textwidth}}{{1.2pt}}}}
\vspace{{0.12cm}}
{{\color{{uomPurple}}\bfseries 速查表}}
\vspace{{0.05cm}}
\setlength{{\fboxsep}}{{5pt}}
\noindent\colorbox{{panelGrey}}{{\begin{{minipage}}{{0.95\textwidth}}
\fontsize{{7.2}}{{8.5}}\selectfont
\renewcommand{{\arraystretch}}{{1.24}}
\begin{{tabular}}{{p{{0.17\textwidth}}p{{0.74\textwidth}}}}
{table_rows}
\end{{tabular}}
\end{{minipage}}}}
\vspace{{0.10cm}}
\noindent\colorbox{{noteCream}}{{\begin{{minipage}}{{0.95\textwidth}}
\fontsize{{8.0}}{{9.4}}\selectfont
{{\bfseries 应答提示：}} {asked}
\end{{minipage}}}}
\vfill
\hfill{{\color{{textDark}}\scriptsize {slide.number} / {len(SLIDES)}}}
\end{{frame}}

"""
            )
            continue
        parts.append(
            rf"""\begin{{frame}}[plain,shrink=10]
\vspace*{{0.16cm}}
\begin{{columns}}[T,totalwidth=\textwidth]
\begin{{column}}{{0.72\textwidth}}
{{\fontsize{{16}}{{18}}\selectfont\bfseries {title}}}
\end{{column}}
\begin{{column}}{{0.25\textwidth}}
\raggedleft
\colorbox{{noteCream}}{{\parbox{{0.88\linewidth}}{{\centering\bfseries {timing}}}}}
\end{{column}}
\end{{columns}}
\vspace{{0.10cm}}
{{\color{{uomPurple}}\rule{{\textwidth}}{{1.2pt}}}}
\vspace{{0.18cm}}
{{\color{{uomPurple}}\bfseries 中文讲稿}}
\vspace{{0.06cm}}
\setlength{{\fboxsep}}{{6pt}}
\noindent\colorbox{{panelGrey}}{{\begin{{minipage}}{{0.94\textwidth}}
\justifying\fontsize{{9.4}}{{11.4}}\selectfont
{script}
\end{{minipage}}}}
\vspace{{0.20cm}}
\noindent\colorbox{{noteCream}}{{\begin{{minipage}}{{0.94\textwidth}}
\fontsize{{8.3}}{{9.8}}\selectfont
{{\bfseries 应答提示：}} {asked}
\end{{minipage}}}}
\vfill
\hfill{{\color{{textDark}}\scriptsize {slide.number} / {len(SLIDES)}}}
\end{{frame}}

"""
        )
    parts.append(r"\end{document}" + "\n")
    OUT_SPEAKER_TEX.write_text("".join(parts), encoding="utf-8")


def build_qa_tex() -> None:
    parts = [
        tex_preamble("article"),
        r"""\begin{center}
{\Large\bfseries 脑机接口算法工程师面试项目讲稿与 Q\&A}\\
\vspace{2mm}
{面向脑机接口的闭环控制系统：基于深度学习与强化学习}\\
\vspace{1mm}
{徐正 | 运动想象 EEG 解码与机械臂控制}
\end{center}

\section*{时间摘要}
建议口述控制在 10 到 12 分钟内。第 1 页和第 2 页快速进入主题；技术重点放在 EEGTransformer、迁移微调、8 通道部署、DQN 闭环控制和端到端结果。面试时无需完全按毕业答辩节奏讲，可以把第 16 页直接落到岗位匹配。

\begin{longtable}{p{12mm}p{42mm}p{18mm}p{83mm}}
\textbf{页码} & \textbf{标题} & \textbf{目标} & \textbf{讲述重点}\\\hline
""",
    ]
    for slide in SLIDES:
        parts.append(
            f"{slide.number} & {latex_escape(slide.title)} & {latex_escape(slide.timing)} & {latex_escape(slide.asked)}\\\\\n"
        )
    parts.append(r"\end{longtable}" + "\n\\newpage\n")

    parts.append(r"\section*{逐页中文讲稿}" + "\n")
    for slide in SLIDES:
        parts.append(f"\\subsection*{{第 {slide.number} 页：{latex_escape(slide.title)}（{latex_escape(slide.timing)}）}}\n")
        parts.append(latex_escape(slide.script) + "\n\n")
        parts.append(r"\textbf{应答提示：}" + " " + latex_escape(slide.asked) + "\n\n")

    parts.append(r"\newpage" + "\n" + r"\section*{Q\&A：逐页技术细节}" + "\n")
    for idx, (question, answer) in enumerate(DETAIL_QA, start=1):
        parts.append(f"\\subsection*{{Q{idx}. {latex_escape(question)}}}\n")
        parts.append(latex_escape(answer) + "\n\n")

    parts.append(r"\newpage" + "\n" + r"\section*{Q\&A：反思与边界问题}" + "\n")
    for idx, (question, answer) in enumerate(REFLECTIVE_QA, start=1):
        parts.append(f"\\subsection*{{R{idx}. {latex_escape(question)}}}\n")
        parts.append(latex_escape(answer) + "\n\n")

    parts.append(r"\newpage" + "\n" + r"\section*{Q\&A：对齐上海曦涟科技岗位}" + "\n")
    for idx, (question, answer) in enumerate(JOB_QA, start=1):
        parts.append(f"\\subsection*{{J{idx}. {latex_escape(question)}}}\n")
        parts.append(latex_escape(answer) + "\n\n")

    parts.append(
        r"""\section*{30 秒收尾}
我的项目核心不是把 EEG 分类单点指标做到最高，而是把有噪声的神经电生理表征接入闭环决策系统。通过 EEGTransformer、跨被试预训练、个体微调和 Transformer DQN，我验证了在 EEG 解码不完美的情况下，系统仍能保持接近 99\% 的仿真到达率。这个经验和岗位强调的神经电生理表征学习、下游迁移、训练管线与真实场景闭环评估是高度一致的。

\end{document}
"""
    )
    OUT_QA_TEX.write_text("".join(parts), encoding="utf-8")


def write_notes() -> None:
    lines = [
        "# 中文面试版讲稿备注",
        "",
        "用途：上海曦涟科技脑机接口算法工程师岗位面试。",
        "",
        "关键岗位对齐：",
        "- 多通道神经电生理数据：EEG 多通道时序预处理、窗口化、归一化和通道压缩。",
        "- 表征学习/预训练/迁移：EEGTransformer、跨被试预训练、个体微调；自监督预训练作为下一步。",
        "- 下游任务闭环：DQN 将 EEG 预测作为有噪声证据，用控制成功率和训练速度验证收益。",
        "- 工程实现：MNE/PyTorch、PyBullet、BrainFlow/OpenBCI 接口、SO-101 接口。",
        "- 边界表达：没有做真人 OpenBCI 实时闭环；8 通道结果是离线子集验证。",
        "",
        "逐页节奏：",
    ]
    for slide in SLIDES:
        lines.append(f"- 第 {slide.number} 页（{slide.timing}）：{slide.title}。{slide.asked}")
    OUT_NOTES.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compile_tex(tex_path: Path) -> None:
    subprocess.run(
        ["xelatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
        cwd=tex_path.parent,
        check=True,
        capture_output=True,
        text=True,
    )


def convert_pptx_pdf() -> None:
    subprocess.run(
        [
            "python",
            str(SOFFICE_HELPER),
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(REPORTS),
            str(OUT_PPTX),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def main() -> None:
    build_cn_pptx()
    convert_pptx_pdf()
    build_speaker_tex()
    build_qa_tex()
    write_notes()
    compile_tex(OUT_SPEAKER_TEX)
    compile_tex(OUT_QA_TEX)
    print(f"Wrote {OUT_PPTX}")
    print(f"Wrote {OUT_PRESENTATION_PDF}")
    print(f"Wrote {OUT_SPEAKER_PDF}")
    print(f"Wrote {OUT_QA_PDF}")
    print(f"Wrote {OUT_NOTES}")


if __name__ == "__main__":
    main()
