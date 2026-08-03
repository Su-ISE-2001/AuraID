# EBSD prompts

当前采集 workflow 不依赖 Agent prompt。现有 SDK 的 AgentClient 没有真实模型后端，
因此播放状态、Stage Z/FWD 和 Total Acquisition Time 使用截图留证与显式配置确认值。

后续接入真实视觉后端时，可以为播放状态、数值 OCR、Tilt 状态和采集完成检测添加独立
prompt。Agent 只能输出结构化观察结果；Python workflow 必须校验结果后再决定是否执行
GUI 操作。
