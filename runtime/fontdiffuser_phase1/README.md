# FontDiffuser Phase 1 单风格微调数据格式

> 仅限非商业研究（FontDiffuser 仓库无 LICENSE 文件，README 声明只能用于非商业研究；商用需联系华南理工 Lianwen Jin 教授）。本目录只放说明与数据转换约定，**不包含** FontDiffuser 代码与其权重。

## 1. 数据集结构（已生成：`data/fontdiffuser_dataset/`）

```
data/fontdiffuser_dataset/
  train/
    ContentImage/
      c0001.jpg … c0543.jpg        # 128×128 印刷体字形（内容：要写哪个字），白底黑字
    TargetImage/
      writer0/
        writer0+c0001.jpg …        # 128×128 真实手写单字（目标：写成什么样）
  test/                            # 按“字符”切分的未见字验证集（约 10% 字符）
    ContentImage/…
    TargetImage/writer0/…
  dataset_meta.json                # 统计、测试字符列表、内容字体、说明
  train_phase_1_single_style.sh    # 训练启动脚本（参数为 8 GB 可跑的保守配置）
```

- **单风格**：`TargetImage/` 下只有一个 `writer0/` 目录（一个写作者）。FontDiffuser 的 `FontDataset` 每次从同一个 style 目录随机抽另一张字图做风格参考，所以单风格目录只要有 ≥2 张图即可，不需要多写作者。
- **文件名约定**：`<style>+<content_key>.jpg`；`ContentImage/<content_key>.jpg`。`content_key` 用样本 id（每次出现一个独立键，同字不同次出现会得到不同的内容键，ContentImage 内容相同但文件名不同，保证一一配对）。
- **数据来源**：`data/char_pairs/`（当前 543 对 / 291 字：5 页稿纸照片自动切格 + 逐格 OCR + 清洗）。按字符切分后 **train 495 对 / 264 字，test 48 对 / 29 字**（29 个训练时未见的字符用于验证泛化）。
- **330 字表回收后升级**：把回收的 330 字切成同样的 `metadata.jsonl + images/<id>.png` 结构（每字写两遍更好，同字多实例能提供更真实的风格参考），重跑转换脚本即可替换数据集：
  ```bash
  python scripts/build_fontdiffuser_dataset.py --pairs data/char_pairs --out data/fontdiffuser_dataset --style writer0
  ```

## 2. 需要给 FontDiffuser 的 `train.py` 打两个小补丁（仅本地，非商业研究）

官方 `train.py` 的 Phase 1 从随机初始化训练 44 万步；单风格微调应从官方预训练权重 `ckpt/{unet,style_encoder,content_encoder}.pth` 初始化。只需两处修改（已在本地 `research/FontDiffuser/` 改好验证过）：

**a) `configs/fontdiffuser.py` 加参数**
```python
parser.add_argument("--init_ckpt_dir", type=str, default=None,
                    help="Optional pretrained ckpt dir to initialize phase 1 fine-tuning.")
```

**b) `train.py` 加载模型后加初始化**
```python
if getattr(args, "init_ckpt_dir", None):
    ck = args.init_ckpt_dir
    unet.load_state_dict(torch.load(f"{ck}/unet.pth", map_location="cpu"))
    style_encoder.load_state_dict(torch.load(f"{ck}/style_encoder.pth", map_location="cpu"))
    content_encoder.load_state_dict(torch.load(f"{ck}/content_encoder.pth", map_location="cpu"))
    print(f"Initialized phase-1 fine-tuning from {ck}")
```

> 说明：官方 Phase 2 需要 SCR 预训练权重和「同字不同风格」的负样本，单写作者无法提供；因此单风格只做 Phase 1 目标（噪声 MSE + VGG 感知 + offset 正则），不启用 `--phase_2`。

## 3. 启动 Phase 1 单风格微调

在 FontDiffuser 仓库根目录（`research/FontDiffuser/` 或 `runtime/repos/FontDiffuser/`）：

```bash
# 依赖：accelerate、tensorboard、torchvision 的 VGG16 预训练权重（首次运行会下载约 528 MB）
DATA_ROOT="<repo>/data/fontdiffuser_dataset"
python train.py \
  --seed=123 --experience_name="fontdiffuser_phase1_single_style" \
  --data_root="$DATA_ROOT" --output_dir="outputs/phase1_single_style" --init_ckpt_dir="ckpt" \
  --resolution=96 --style_image_size=96 --content_image_size=96 \
  --content_encoder_downsample_size=3 --channel_attn=True \
  --content_start_channel=64 --style_start_channel=64 \
  --train_batch_size=2 --gradient_accumulation_steps=4 \
  --max_train_steps=12000 --ckpt_interval=2000 --log_interval=50 \
  --learning_rate=1e-5 --lr_scheduler=constant --lr_warmup_steps=500 \
  --perceptual_coefficient=0.01 --offset_coefficient=0.5 --drop_prob=0.1 \
  --mixed_precision=fp16
```

- 也可用 `accelerate launch train.py …`（等价；需先 `accelerate config` 选单卡）。
- 8 GB 显存保守配置：`train_batch_size=2`、`gradient_accumulation_steps=4`、`mixed_precision=fp16`；若 OOM 改 `train_batch_size=1`、`grad_accum=8`，关闭其他占显存程序；16–24 GB 可把 batch 提到 8–16、步数 3–5 万。
- 官方 `train_phase_1.sh` 的策略是 440k 步 / lr 1e-4 从零训；微调建议 **lr 1e-5、常数调度、1–3 万步**，避免破坏预训练权重。
- 训练产物在 `output_dir/global_step_<N>/{unet.pth, style_encoder.pth, content_encoder.pth, total_model.pth}`；直接用它们替换 `ckpt/` 即可给 `runtime/fontdiffuser_runner.py` 使用（`--ckpt outputs/phase1_single_style/global_step_<N>`）。

## 4. 产物如何回到 InkPlot

```bash
python runtime/fontdiffuser_runner.py --repo research/FontDiffuser \
  --ckpt research/FontDiffuser/outputs/phase1_single_style/global_step_12000 \
  --text "见字如面" --style <一张干净的写作者手写字图> --out data/fontdiffuser_out
```

→ 每字输出 96×96 PNG → 可接 `core/glyph_engine` 的整页排版 → 矢量化 → 相机对准 → G-code。

## 5. 本机 smoke 测试状态（已跑通）

- 数据转换、`--init_ckpt_dir` 补丁、数据集加载、前向/反向/优化器更新均已在本机跑通：
  - RTX 5070 Laptop 8 GB，`train_batch_size=1`、`gradient_accumulation_steps=1`、`mixed_precision=fp16`、初始化自官方 `ckpt/`；
  - 3 步共 **18.4 s**（平均 4.3 s/it，首步含初始化 10 s 左右），step_loss：0.0960 → 0.0561 → 0.0561，未 OOM；
  - 说明：VGG16 感知损失权重（`vgg16-397923af.pth`，528 MB）需先就位（本机已下载到 torch hub 缓存）。
- 耗时评估：8 GB 单卡 batch 1 约 4.3 s/步；跑 12000 步会非常久。建议：
  - 本机快速试验：`train_batch_size=1`、`gradient_accumulation_steps=4`、`max_train_steps=1500~3000`（约 2–4 小时起步，先看 500 步采样是否变好）；
  - 正式单风格微调：租 24 GB 云卡（batch 8–16、1–3 万步），或减少步数并配合较低 lr 早停。
- 训练产物目录：`outputs/<OUT_DIR>/global_step_<N>/{unet.pth, style_encoder.pth, content_encoder.pth, total_model.pth}`；未到 `ckpt_interval` 时不会落盘，smoke 3 步无权重文件属于正常。
