# 运行 Fetch

## 环境

使用已配置的 Linux NVIDIA 主机、Isaac Sim 5.1 镜像、ROS Noetic SLAM 镜像、构建好的 Fetch / AWS Small House USD、EGO 动态库，以及项目视觉环境。分别见 `scripts/assets.sh`、`sim/assets.py`、`slam/build.sh`、`planner/build.sh`。将 `HOUSE_DATA` 指向含有 assets、build、vision、vendor、models 的任务目录。共享资产通过 `HOUSE_ASSET_DATA` 只读挂载，运行日志和技能库写入本次的 HOUSE_DATA。路径要足够短以容纳 Unix socket。用 `HOUSE_GPU_INDEX` 选择已分配的物理卡。

规划器权重为 `Qwen/Qwen3-VL-8B-Instruct`，revision 为 `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`，存于 `$HOUSE_DATA/models/Qwen3-VL-8B-Instruct`。在兼容的 PyTorch 环境安装 Transformers 4.57.6。需要与原有感知环境隔离时，将规划器依赖安装到 `$HOUSE_DATA/planner-deps` 或通过 `HOUSE_PLANNER_DEPS` 指定目录。感知服务继续使用原来的 Grounding DINO、SAM 2 和 GraspNet 环境。

## 在同一住宅里连续发指令

```bash
HOUSE_SCENARIO=shirt ./robotctl start
./robotctl session
./robotctl stop
```

`session` 在当前世界里逐条接受自然语言，使用新画面、最新空间记忆和技能回执。每条指令独立记录，并把最近四条指令和公开回执作为后续语言上下文。shirt 场景在卧室床上增加可折叠的 T 恤；默认 standard 场景适用于瓶子、纸盒和抽屉。也可用 `./robotctl agent --task 'Open the kitchen drawer and close it again.'` 先从程序菜单选技，或者用 `--stepwise` 让 Qwen 直接选择下一步操作。收到地点澄清时，查看实际报告并用 `agent --resume SESSION --confirm-location` 明确确认。`mission` 为单条指令创建独立世界。

## 在仿真中教学

```bash
./robotctl practice --task 'Fold the bedroom shirt, then come back to the center of the living room and wait.' \
  --contract fold-return --scenario shirt --student-attempts 2 --teacher-rounds 2 \
  --teacher-evidence public --seed 2112 --device cuda:0
./robotctl library handbook
```

首次失败的公开回执传给学生用于修订。在独立验收未通过时，候选程序和拒绝结果可参与下一次修订。达到学生尝试次数后才请求 Teacher。`--teacher-rounds 0` 关闭外部教学。`--teacher-evidence privileged` 允许 Teacher 收到失败回合的部分物理状态；默认 public 模式只传公开观测和失败上下文。主机的物理评分在两种模式下都独立进行。

Teacher 可使用已登录的 Codex CLI，或使用 `HOUSE_TEACHER_SOCKET` 指向 `python -m scripts.simulation_teacher --listen PATH` 提供的私有 socket。远端主机可以通过 SSH Unix socket 转发连接本地 Teacher。手册、程序、物理验收回执和学生复用记录位于 `$HOUSE_DATA/skill-library`，也可使用 `HOUSE_SKILL_NAMESPACE` 隔离。部署时带上相同控制器版本的技能库。控制器身份变化后需要重新验收。

## 独立测试

`./robotctl check-tasks` 在每个独立场景里把原始自然语言指令交给本地 Qwen。八项基础任务来自 `tasks/household.json`，三项扩展任务来自 `household/skill_validation.py`。库存查询、条件整理和条件引导各测桌面与地面两种初态。用 `--task cleanup` 等参数可以指定复测项；每完成一个场景，程序就将种子、起点、规划器状态、物理评分和日志编号写入 `$HOUSE_DATA/benchmarks/local-planner-*/results.json`。同一世界中的多轮指令由下面的 `sequence` 单独测试。

```bash
PYTHONPATH=. "$HOUSE_DATA/vision/bin/python" -m unittest discover -s tests -p '*.py'
./robotctl sequence tasks/sequences/kitchen-bedroom.json --seed 2113
./robotctl sequence tasks/sequences/bedroom-kitchen.json --seed 2114
./robotctl sequence tasks/sequences/drawer-and-fold.json --seed 2116
```

`sequence` 启动一个世界，依次把自然语言交给 Qwen。评测器在每条指令结束后只读该指令时间段内的物理和动作日志。某一步未达标会使全序列失败，但余下指令仍可在同一世界独立评分。遇到需要确认或等待新技能验收的情况时，序列暂停。各回合的 `sequence.json` 记录实际完成到哪一步；`agent-sessions` 存模型选择与公开回执。序列包含定义好的测试，实测情况见工作记录。

## 给出新任务

1. 用一句自然语言描述目标、目的地，以及需要维持的最终状态。运行 `./robotctl library catalog` 可以看到公开动作、已入库程序和可用的物理判据。`agent`、`session` 可以在同一世界执行指令；需要积累可跨回合使用的新技能时用 `practice`。
2. 若已有独立判据能验证整个任务，直接用 `practice --task '…'`。也可显式绑定兼容的复合目标，例如 `--contract 'all:leave-open+cleanup'`。这要求同一回合既保持抽屉打开，又把纸盒放进废纸篓。仅有两个终态判据时无法认证操作先后顺序。
3. 新增物理效果时，在 `sim/` 添加必要的物体机制或传感器，在 `household/skill_validation.py` 描述判据、公开动作和独立重置场景。用物理轨迹评分，例如衣物折后形状、实际夹持和脱手、回到指定房间后是否停稳。若现有动作不足，Astra 可通过受限反馈控制接口提出新的底盘或腕部操作。硬件缺少对应自由度时需调整任务或仿真系统。
4. 设置学生尝试次数和 Teacher 轮数。查看 `skill-library/practice` 中的失败、提交和验收记录。验收通过后查看 `library handbook`，再用普通 `session` 以新的措辞或起点测试。比较实际调用的版本和独立评分，确认复用及泛化情况。
