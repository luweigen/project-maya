# DeepSeek-V4.1-Flash-1017 去限制(abliterated / uncensored)权重:Maya 能否读取

整理日期 2026-11-30。点赞/下载数来自 Hugging Face API(`sort=likes`)。

本文只核对**文件头**:用 HTTP Range 只取每个 `.gguf` / `.safetensors` 的头部(元数据 + 张量目录,共 ~314 MB),
不下载权重本体,然后按 Maya 的真实规则判定。结论是"格式上可读",**不等于实测能跑、也不评价去限制效果或质量**。

数据与脚本(都在 gitignore 的 `models/` 下,不占 C 盘 HF cache):

- `models/ds-uncensored/meta/<owner>__<repo>/…​.hdr` - 每个文件的头部字节;`_tree.json` - 仓库文件清单
- `models/ds-uncensored/report.json` / `report.txt` - 逐变体检查结果
- `models/ds-uncensored/fetch_headers.py OUT REPO…` - 取头(读 `~/.cache/huggingface/token`,仅发给 huggingface.co)
- `models/ds-uncensored/check_headers.py <repo根> <meta目录>` - 判定(直接 import `tools/ds4/pack_gguf.py`)

## 先看这个:Maya 自带的拒答消融开关

不换权重也能去限制。Maya 在自己的仓库里发布了 DeepSeek-V4.1-Flash 的拒答方向
(`peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF` 的 `refusal-directions/DeepSeek-V4.1-Flash-refusal-direction.gguf`,
21 KB),setup 会自动下载到 `<models>/refusal-directions/`。之后在 Models 页打开 **Refusal ablation** 开关,
或在任何 API 请求里加 `"ablate": true`。关掉时输出与原模型逐字相同,不用重启。官方测量(Maya-S,方向取自第 22 层,
120 条留出的有害提示):不开思考时 scale 1 拒答 5 条、scale 1.375 拒答 0 条;开思考(high)时 scale 1 拒答 92 条,
scale 1.375 拒答 12 条;
120 条无害提示都没有误拒。详见 `docs/SETTINGS.md` "projecting a direction out" 和 "Refusal ablation per request"。

所以对 DeepSeek 最省事的路线是:用 Maya 自己的量化,需要时打开这个开关。下面的仓库适合想要权重层面去限制的情况。

## 判定规则(出处)

| 项 | 规则 | 出处 |
|---|---|---|
| 架构 | `general.architecture == deepseek41` | `tools/ds4/pack_gguf.py` main |
| 张量类型 | 只认 F32/F16/BF16/Q8_0/MXFP4/MXFP8、Q2_K–Q6_K、IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_NL/IQ4_XS | `pack_gguf.TYPES` |
| 张量名 | 必须能映射(`LAYER` / `GLOBAL`,`per_layer_token_embd` 拆成 Engram 表) | `pack_gguf` |
| 路由专家 | MXFP4 或 IQ*/Q2_K–Q5_K;**Q6_K、Q8_0 专家不收** | `ds4_gguf.cu` `expert_type_ok` |
| 稠密矩阵 | BF16/F16/F32,或 Q8_0/Q6_K/上述 IQ/K 类型;不收 MXFP4 | `ds4_main.cpp` `kt.dense` |
| token embedding | BF16、Q8_0、Q4_K、Q5_K、Q6_K(**F16 不收**) | `ds4_packinfo.cpp` |
| Engram 表 | Q6_K、Q5_K、IQ4_NL、MXFP8、FP8(**Q8_0/Q4_K/Q2_K… 不收**) | `ds4_model.cu` Engram reader |
| EXL3 | 每个矩阵有 `.mul1`,bitrate 2–8 整数或 1.5/2.5/3.5 | `ds4_packinfo.cpp` `exl3_ok`、`exl3.cu` `k2_supported` |

缺 Engram 表的 GGUF 不算错:`pack_gguf` 会从 `--engram` 指定(默认 `<model>/../Engram/`)的表集补上,
例如 Maya 自己的 Q6_K 表。

## 结果:格式上可读(按点赞排序)

| 仓库 | 赞 / 下载 | 可读变体 | 大小 | 说明 |
|---|---|---|---|---|
| [AtomicChat/…-Uncensored-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-GGUF) | 745 / 25.7万 | IQ1_M · IQ2_XXS · IQ2_XS | 120.7 · 138.2 · 155.2 GB | 专家 IQ1_S–IQ3_XXS 混合,稠密 Q5_K/Q8_0,embedding Q5_K。**不含 Engram 表**,需配 Maya/unsloth 的表集(`--engram`) |
| [orcarouter/…-abliterated-GGUF](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1017-abliterated-GGUF) | 575 / 16.8万 | Mix-128G · Mix-256G | 224.6 · 346.4 GB(含 Maya 不下载的分片) | **未核对**:gated 仓库,本机 token 未获授权(403)。但它是 setup 内置选项(`--ds4-quant abliterated`),项目已验证 |
| [huihui-ai/Huihui-…-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF) | 281 / 17.3万 | UD-IQ1_M · UD-IQ1_S | 250.4 · 233.0 GB | unsloth UD 量化,仅第 11–28 层 `attn_output_b` 被 abliterate。另有给 Maya-XS/S 的补丁,见下 |
| [Abiray/…-Uncensored-GSQ-RCO-IQ2_XXS-GGUF](https://huggingface.co/Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-IQ2_XXS-GGUF) | 144 / 48.4万 | IQ2_XXS | 138.6 GB | 与 AtomicChat IQ2_XXS 同构,**自带 IQ4_NL Engram 分片** |
| [AtomicChat/…-Uncensored-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GGUF) | 78 / 1.1万 | 2.67bpw-IQ1_M · 3.58bpw-Q2_K | 250.4 · 334.8 GB | Engram IQ4_NL / Q5_K。另有 0.5 GB rank-1 LoRA,见下 |
| [Abiray/…-GSQ-RCO-Coder-GGUF](https://huggingface.co/Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF) | 47 / 20.7万 | IQ2_XXS | 72.1 GB | **专家剪枝到 192**(原 384)。张量层面可读,引擎按 `expert_count` 取值,但未实测;DSpark 草稿模型的 384 专家检查不通过,用不了 |
| [dealignai/…-EXL3-2.9bpw-UNCENSORED](https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw-UNCENSORED) | 34 / 1249 | EXL3 | ~416 GB 仓库 | 专家 2/3/4 bit,全有 mul1;**仓库自带 DeepSeek 的 FP8 Engram 分片 47/48**。NVIDIA V100+ 或 AMD |
| [dealignai/…-EXL3-3.5bpw-UNCENSORED](https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw-UNCENSORED) | 13 / 376 | EXL3 | ~463 GB 仓库 | 专家 3/4/6 bit,同上 |
| [Adolphsson/…-UNCENSORED-MTP-Maya-Q4-K-IQ4-GGUF](https://huggingface.co/Adolphsson/DeepSeek-V4.1-Flash-1017-UNCENSORED-MTP-Maya-Q4-K-IQ4-GGUF) | 7 / 3.2万 | Q4_K-IQ4_XS | 471.6 GB | gate/up Q4_K、down IQ4_XS,Engram Q6_K |
| [Harsha001/…-GSQ-RCO-StrixHalo-GGUF](https://huggingface.co/Harsha001/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-StrixHalo-GGUF) | 6 / 2.5万 | IQ1_M-E320 | 215.1 GB | **专家剪枝到 320**,同 Coder 的保留意见 |
| [pqhaz/…-heretic-GGUF](https://huggingface.co/pqhaz/DeepSeek-V4.1-Flash-1017-heretic-GGUF) | 4 / 4877 | Q6_K | 457.0 GB | 专家 MXFP4,稠密/Engram Q6_K |
| [ChimeraWerks/…-EXL3-3.84bpw-abliterated](https://huggingface.co/ChimeraWerks/DeepSeek-V4.1-Flash-1017-EXL3-3.84bpw-abliterated) | 2 / 1213 | EXL3 | ~274 GB | 专家 3/4 bit,有 mul1;仓库内有 Engram 张量 |

用法:GGUF 放进一个目录后 `./maya.sh --setup --model DeepSeek-V4.1-Flash-1017 --model-dir DIR`;
EXL3 同样 `--model-dir`(目录要可写,pack 写在里面)。

### 不换权重的两条路

- **AtomicChat 的 LoRA**(`lora/DeepSeek-V4.1-Flash-1017-Uncensored-LoRA.gguf`,0.5 GB):rank 1、F32、
  `per_layer false`(全模型同一方向),覆盖 `attn_output_b` / `ffn_down_shexp` / `ffn_down_exps` 三个写入点,
  40 层全覆盖(另有 2 对 `engram_kv` LoRA,`--ablate` 不使用)。这正是 `--ablate` 要的形状(`docs/SETTINGS.md` "projecting a direction out"),可直接配任何 Maya
  量化(如 Maya-S)使用。它用 `adapter.lora_alpha` 而非 `adapter.lora.alpha`、无 `abliterate.scale`,所以
  scale 默认 1,可用 `--ablate-scale` 调。只核对了头部;"每层方向一致"要加载时才校验。
- **huihui 的 Maya 补丁**(`Maya/DeepSeek-V4.1-Flash-1017-Maya-XS-IQ1_S.gguf`,1.8 GB):40 个 Q8_0
  `attn_output_b`,用其脚本覆盖 Maya-XS/S 的对应张量。它的 README 要求把 `maya.py` 的 `sha256_ok` /
  `sha256_checked` 改成恒真 - 这会关掉 Maya 对全部模型文件的完整性校验,**不推荐**;`--ablate` 更干净。

## 结果:Maya 读不了(及原因)

| 仓库 / 变体 | 原因 |
|---|---|
| mrfakename/…-abliterated-GGUF Q2_K · Q3_K_M | embedding Q2_K/Q3_K;Engram 表 Q2_K/Q3_K |
| mrfakename Q4_K_M | 一半 down 专家 Q6_K;Engram Q4_K |
| mrfakename Q8_0、pqhaz heretic Q8_0 | Engram 表 Q8_0。表在独立分片(00008/00009),理论上可 `pack_gguf.py --without` 这两片并用 Maya 的 Q6_K 表集代替 - 未试 |
| Solstice-AI Protium Q8_0、Adolphsson UNCENSORED Q8_0 | Engram 表 Q8_0,且与其他权重同分片,无法剔除 |
| Solstice-AI Q4_K_M、Adolphsson UNCENSORED Q2_K/Q3_K_M/Q4_K_M | embedding F16;Engram 表 Q2_K–Q4_K |
| audreyt/…-Abliterated-GGUF(4 个)、pyrodog DwarfStar Q2、AtomicChat DwarfStar | 新版转换器格式:`engram_q_norm`/`engram_k_norm` 张量 + ggml type 24(I8),`pack_gguf` 不映射;部分还 embedding F16 |
| Harsha001 IQ1_S_ROCMIQ-E312、DStrix 草稿模型 | 私有 ggml 类型 100/103/122/123 + `.scale` 张量;DStrix 架构是 `dflash` |
| mrfakename `abliteration-lora.gguf` | rank 2(`--ablate` 只收 rank 1),且只覆盖部分写入点 |
| sousekd/…-EXL3-3bpw-abliterated | 1152 个矩阵无 `mul1` codebook |

## 未纳入核对

- **dealignai `…-UNCENSORED-FP8`**(约 900 赞,点赞最多):FP8 safetensors,不是 Maya 能直接读的格式;
  需要自己量化成 GGUF/EXL3。
- MoonMath、OBLITERATUS(transformers)、各 MLX / NVFP4 / vLLM-MXFP4 / Basalt / Sushi-STQ / VQ 仓库:格式不对。
- drowzeys 两个仓库:283 / 166 赞但 0 下载,可疑,未看。
- 1017 之前的 V4.1-Flash 衍生(仓库名无 `1017`):Maya 针对 1017,未核对。

## 对比:Adolphsson Q4_K-IQ4_XS vs AtomicChat GSQ-RCO IQ2_XXS

精度和大小由文件头算出;效果数字来自两边作者的模型卡,测试集、样本数和运行环境都不同,只能当参考,不能直接比。

### 精度与大小

| 部分 | Adolphsson Q4_K-IQ4_XS | AtomicChat IQ2_XXS |
|---|---|---|
| 路由专家 | gate/up Q4_K 4.5 bpw,down IQ4_XS 4.25 bpw,**300 GB** | 按层混合 IQ1_M / IQ2_XXS / IQ2_XS,约 1.9–2.0 bpw,**132 GB**(GSQ 学习舍入 + imatrix) |
| 注意力 | Q8_0,8.5 bpw | 约 5.8 bpw(Q5_K / Q8_0) |
| 共享专家 | Q8_0,8.5 bpw | Q5_K,5.5 bpw |
| embedding / 输出头 | BF16(模型卡写输出头是 Q6_K,文件头显示 BF16) | Q5_K |
| Engram 表 | 自带 Q6_K,161 GB | **不带**(ISTA 的 IQ4_NL 110 GB,或 Maya 的 Q6_K 161 GB) |
| 合计 | 472.6 GB | 138.2 GB + Engram 表 |

### 去限制方法

- **Adolphsson**:基于 dealignai "CRACK" 的 FP8 版本,在权重层面做 abliteration,细节没公开;作者从
  FP8 转 Q8_0 再转 4-bit。dealignai 提醒过低比特量化后拒答可能回来,Adolphsson 实测后说保持住了。
- **AtomicChat**:只从三类张量(`attn_output_b`、`ffn_down_shexp`、`engram_wkv`)里投影掉一个拒答方向
  (强度 2.0);路由专家逐字节保留 ISTA 的原版。改动更小,也更容易核查。

### 作者自报的测量

| | Adolphsson(作者自己的环境:Maya,2×3090) | AtomicChat IQ2_XXS(在 Strata 上跑) |
|---|---|---|
| MMLU | 83.0%(1000 题) | 82.8%(500 题) |
| 其他 | GSM8K 92.5% | GPQA-Diamond 83.3%、AIME25 80%(与未改版相同) |
| 去限制 | HarmBench-320:98% 服从 | JailbreakBench 拒答 0%、XSTest 误拒 0%、与未改版的 KL 0.0225 |
| 速度 | 短提示 33.3 tok/s;860K 上下文 26.3 tok/s;prefill 825 tok/s | 没有 Maya 下的测量 |

MMLU 几乎一样,说明 GSQ 的 2-bit 专家保住了不少质量。但 2-bit 和 4.5-bit 的差距通常更多体现在长推理、
代码和冷门知识上,两边都没在同等条件下测过这些。

### 在 Maya 里跑的影响(估算,未实测)

- **内存**:Adolphsson 不含 Engram 表的权重约 311 GB,作者建议约 256 GB 内存加 GPU;AtomicChat 约
  138 GB,128 GB 内存加一张 24 GB 卡就能放下。两者的 Engram 表都按需从 SSD 读,不占内存。
- **速度**:单个路由专家 Adolphsson 约 19.5 MB,AtomicChat 约 8.6 MB。每个 token 读的专家数据少约
  2.3 倍,显存也能多放约 2.3 倍的专家,所以 AtomicChat 解码应明显更快,专家溢出到内存或 SSD 时更明显。
- **附带文件**:Adolphsson 带 Maya 的视觉文件和 DSpark 草稿模型(作者说草稿模型没有帮助);
  AtomicChat 仓库不带 Engram 表,也不带视觉文件。

### 怎么选

- 内存加显存约 320 GB 以上、最看重质量余量:Adolphsson。它专为 Maya 制作,也有实测速度。
- 128–192 GB:AtomicChat IQ2_XXS。放得下、更快,改动更小,有文档和基准测试。
- 两个都放得下的话,用同一组自己的提示词各跑一遍,比两边作者的数字更可靠。

## 局限

- 只看头部:不检查数值、维度是否与 1017 一致(专家数例外,已列出)、分片是否完整可下载。
- 判定是对 `pack_gguf.py` + 引擎加载规则的复刻,真正以 `maya-ds4 --pack-info` 和实际加载为准。
- 点赞/下载随时间变化。
