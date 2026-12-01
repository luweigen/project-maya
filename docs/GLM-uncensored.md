# GLM-5.3-Flash 去限制(abliterated / uncensored / derisked)版本:Maya 能否读取

整理日期 2026-12-01。点赞/下载数来自 Hugging Face API(`sort=likes`)。

方法同 [DS-uncensored.md](DS-uncensored.md):只用 HTTP Range 取每个 `.gguf` / `.safetensors` 的**文件头**
(元数据 + 张量目录,共约 605 MB),不下载权重本体,再按 Maya 读 GLM-5.3-Flash 的真实规则判定。结论是"格式上
可读",**不等于实测能跑,也不评价去限制效果或质量**。

数据与脚本(都在 gitignore 的 `models/` 下,不占 C 盘 HF cache):

- `models/glm-uncensored/meta/<owner>__<repo>/…​.hdr` - 每个文件的头部字节;`_tree.json` - 仓库文件清单
- `models/glm-uncensored/report.json` / `report.txt` - 逐变体检查结果
- `models/glm-uncensored/fetch_headers.py OUT REPO…` - 取头
- `models/glm-uncensored/check_glm.py <meta目录>` - 判定

## 先看这个:Maya 自带的拒答消融开关

不换权重也能去限制。Maya 在自己的仓库里发布了 GLM-5.3-Flash 的拒答方向
(`peasantsmith/GLM-5.3-Flash-Maya-GGUF` 的 `refusal-directions/GLM-5.3-Flash-refusal-direction.gguf`,16.9 KB),
setup 会自动下载到 `<models>/refusal-directions/`。之后:

- Models 页的 **Refusal ablation** 开关设默认值,网页聊天每个对话有自己的开关;
- 任何 API(OpenAI Chat Completions / Responses、Anthropic Messages、`/api/chat`)请求里加 `"ablate": true`;
- 关掉时输出与原模型逐字相同;不用重启,不改 pack。

引擎把这个方向从每层的注意力输出和 FFN 输出里投影掉(`docs/SETTINGS.md` "Refusal ablation per request")。
官方测量(Maya-XS,`--ablate-scale 1.5`,开思考,24 条有害提示):拒答 22 → 0,但有 4 条写到 token 上限没给出
答案。适用于 Maya 的所有 GLM-5.3-Flash 量化;对某个具体量化的效果要自己测。

**所以最省事的路线是:继续用 Maya 自己的量化,按需打开这个开关。** 下面的仓库适合想要"权重层面"去限制、
或不想每次开开关的情况。

## 判定规则(出处)

| 项 | 规则 | 出处 |
|---|---|---|
| 架构 | 第一个分片的 `general.architecture` 为 `glm5-next` 或 `glm5next` | `maya.py` `GLM_ARCHS`、`local_first` |
| 路由专家 | `ffn_gate/up/down_exps` 为 IQ1_S、IQ1_M、IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、IQ3_S、IQ4_XS、Q2_K–Q6_K、Q8_0 之一(**F16/BF16、MXFP4、IQ4_NL 专家不行**) | `glm_fast.cu` `moe_gate_up` / `moe_down` |
| 稠密矩阵 | 常见 ggml 类型都可以,打包时会转换 | pack |
| EXL3 | 1–8 bit 整数 bitrate 配任何 codebook;1.5 / 2.5 / 3.5 bit 只能配 mul1;每层 gate 和 up 的 bitrate 必须相同 | `glm_model.cu` exl3 表 |
| 运行时去限制 | `--ablate` 只收 control vector(一个方向);**LoRA adapter 不收**(那是 DeepSeek 的功能) | `docs/SETTINGS.md` |

不在 Maya 列表里的 GGUF 用 `./maya.sh --setup --gguf-dir DIR`(实验性:能跑,但 Maya 没测过);
EXL3 用 `--model-dir DIR`。Maya 自己的 Derisked 量化也通过了这套检查,用来验证规则。

## 结果:格式上可读的 GGUF(按点赞排序)

| 仓库 | 赞 / 下载 | 可读变体(大小) | 来源与去限制方法 |
|---|---|---|---|
| [huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF) | 478 / 8.6万 | UD-IQ1_S 93.1 · UD-IQ1_M 97.6 · UD-IQ2_XXS 101.8 · UD-Q2_K_XL 108.7 · UD-IQ3_XXS 120.4 · UD-Q3_K_XL 147.5 · UD-IQ4_XS 156.8 · UD-Q4_K_XL 199.7 · UD-Q5_K_XL 240.3 · UD-Q6_K_XL 291.8 GB | 用 transformers 做 abliteration(作者自称"粗糙的概念验证"),再按 unsloth 的 UD 配方量化。后几个分片的架构标签写成 `glm5next` / `glm-dsa`,但 Maya 只读第一个分片(正确的 `glm5-next`),不影响 |
| [BoldingBuilds/orcarouter_GLM-5.3-Flash-Uncensored-GGUF](https://huggingface.co/BoldingBuilds/orcarouter_GLM-5.3-Flash-Uncensored-GGUF) | 46 / 3.8万 | IQ2_XXS 97.1 · IQ2_S 107.5 · IQ2_M 121.6 · IQ3_XXS 134.3 GB | orcarouter 的 Uncensored-FP8(拒答方向直接写进官方 FP8 权重)做的 imatrix 量化;卡片有 IQ3_XXS 的 JailbreakBench / HumanEval 和 KL 数据 |
| [DogContext/GLM-5.3-Flash-Uncensored-Q2-ds4](https://huggingface.co/DogContext/GLM-5.3-Flash-Uncensored-Q2-ds4) | 26 / 3.1万 | IQ2 单文件 96.5 GB | 为 antirez 的 ds4 引擎做的 imatrix 约 2-bit 版本,带 MTP;文件是标准 GGUF |
| [AliceThirty/GLM-5.3-Flash-UNCENSORED-GGUF](https://huggingface.co/AliceThirty/GLM-5.3-Flash-UNCENSORED-GGUF) | 23 / 5105 | UD-IQ1_M 97.8 · UD-Q2_K_XL 108.7 · UD-IQ3_XXS 120.6 · UD-Q3_K_XL 147.3 · UD-Q4_K_XL 199.9 · UD-Q5_K_XL 240.5 GB | 合并了 MorinoNushi 的 Heretic LoRA V3。V2 仓库(4 赞)另有 UD-Q4_K_XL 199.9 GB,同样可读 |
| [marcorez8/…-Heretic-V2-UD-IQ4_XS](https://huggingface.co/marcorez8/GLM-5.3-Flash-Abliterated-Heretic-V2-UD-IQ4_XS) | 22 / 1339 | UD-IQ4_XS 156.8 GB | Heretic LoRA V2 合并进 unsloth UD-IQ4_XS。`_Rewrite/` 文件夹只有 1 个分片,忽略 |
| [alesha-pro/GLM-5.3-Flash-abliterated-Maya-M-GGUF](https://huggingface.co/alesha-pro/GLM-5.3-Flash-abliterated-Maya-M-GGUF) | 19 / 3.0万 | Maya-M 116.0 GB | **权重就是原版 Maya-M**(旧的第一个分片)。去限制靠作者的每层 3 方向向量加 Maya 引擎补丁(一个 fork);上游 Maya 只会把它当普通 Maya-M 跑 |
| [peasantsmith/GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-GGUF](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-GGUF) | 14 / 2.3万 | Maya-M-Derisked 116.0 GB | **Maya setup 内置**(`--model glm-maya-m-derisked`)。Blackfrost_AI 用定向权重修改(DWM)减少一刀切的拒答;实验性,质量未测 |
| [GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF](https://huggingface.co/GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF) | 13 / 4.8万 | Q4 137.1 · Q6 234.9 · Q8 333.2 GB | 层数 45(其他仓库是 46),可能去掉了 MTP 层,那样就不能用 MTP 做草稿(未核实) |
| [Baekpica/…-Uncensored-Mixed-Quant-GGUF](https://huggingface.co/Baekpica/GLM-5.3-Flash-Uncensored-Mixed-Quant-GGUF) | 8 / 3183 | IQ2_XXS/IQ2_XS/Q2_K 混合 93.9 GB | 来自 orcarouter FP8,为 ds4-dfm-rs 做的;文件是标准 GGUF |
| [mrfakename/GLM-5.3-Flash-abliterated-GGUF](https://huggingface.co/mrfakename/GLM-5.3-Flash-abliterated-GGUF) | 6 / 1111 | UD-Q2_K_XL 108.7 · UD-Q4_K_XL 199.7 · Q8_0 341.0 GB | 去掉一个二维拒答子空间(聊天模式和思考模式各一个方向) |
| [BoldingBuilds/GLM-5.3-Flash-Uncensored-GGUF](https://huggingface.co/BoldingBuilds/GLM-5.3-Flash-Uncensored-GGUF) | 4 / 19.6万 | IQ1S 76.8 GB | 赞少但下载最多;权重编辑去拒答 |
| [ahmed22xa/GLM-5.3-Flash-Heretic-Maya-2bit](https://huggingface.co/ahmed22xa/GLM-5.3-Flash-Heretic-Maya-2bit) | 1 / 4330 | 73.5 GB | Heretic V3(Optuna 调过的 adapter)改动的 67 个张量合并进权重,按 Maya 配方做 2-bit 专家。作者在 Maya 上实测:20 次 0 次硬拒答,解码 25 tok/s |

## 结果:格式上可读的 EXL3(NVIDIA V100 及以上,或 AMD;`--model-dir`)

| 仓库 | 赞 / 下载 | 大小 | 专家 bitrate | 来源 |
|---|---|---|---|---|
| [Mia-AiLab/GLM-5.3-Flash-DERISKED-Cyber-EXL3-4bpw](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-DERISKED-Cyber-EXL3-4bpw) | 39 / 345 | 175.6 GB | 4-bit(mcg) | Blackfrost 的 Derisked BF16;embedding / lm_head 保持 BF16 |
| [MikeRoz/…-Uncensored-4.05bpw-h6-exl3](https://huggingface.co/MikeRoz/GLM-5.3-Flash-Uncensored-4.05bpw-h6-exl3) | 13 / 338 | 165.1 GB | 4-bit(mul1) | orcarouter Uncensored-FP8 |
| [MikeRoz/…-3.05bpw-h6-exl3](https://huggingface.co/MikeRoz/GLM-5.3-Flash-Uncensored-3.05bpw-h6-exl3) | 9 / 374 | 126.1 GB | 3/4-bit | 同上 |
| [MikeRoz/…-2.51bpw-h6-exl3](https://huggingface.co/MikeRoz/GLM-5.3-Flash-Uncensored-2.51bpw-h6-exl3) | 4 / 464 | 105.3 GB | 2/3/4-bit | 同上 |
| [yamz-labs/GLM-5.3-Flash-EXL3-Yamz-Uncensored](https://huggingface.co/yamz-labs/GLM-5.3-Flash-EXL3-Yamz-Uncensored) | 8 / 156 | 99.6 GB | 2/3-bit | **权重与原版逐字节相同**,去限制靠作者引擎读的方向文件;在 Maya 上就是普通模型 |
| [genevera/GLM-5.3-Flash-Uncensored-EXL3-2.5bpw](https://huggingface.co/genevera/GLM-5.3-Flash-Uncensored-EXL3-2.5bpw) | 4 / 180 | 105.8 GB | 2/3/4-bit | dealignai 的 CRACK FP8 |
| [bullerwins/GLM-5.3-Flash-exl3-4bpw-ablit](https://huggingface.co/bullerwins/GLM-5.3-Flash-exl3-4bpw-ablit) | 4 / 151 | 175.6 GB | 4-bit(mcg) | 注意力输出张量取自 dealignai NVFP4;作者测 Refusal32:32/32 不拒答 |
| [alesha-pro/…-abliterated-exl3-2.05bpw](https://huggingface.co/alesha-pro/GLM-5.3-Flash-abliterated-exl3-2.05bpw) / [2.4bpw-mix](https://huggingface.co/alesha-pro/GLM-5.3-Flash-abliterated-exl3-2.4bpw-mix) | 3 / 174、3 / 146 | 85.2 / 98.1 GB | 2/3-bit | **权重是 turboderp 原版**,去限制靠作者 exllamav3 fork 里的向量;在 Maya 上就是普通模型 |

## 未能核对(gated 仓库,本机 token 无权限,403)

- [orcarouter/GLM-5.3-Flash-Uncensored-GGUF](https://huggingface.co/orcarouter/GLM-5.3-Flash-Uncensored-GGUF)(194 赞):Q2_K / Q3_K_M / Q4_K_M / Q6_K / Q8_0。
  这些都是 Maya 专家能读的类型,大概率可读;BoldingBuilds 的 imatrix 版本(上表)来源相同,已核对。
- [Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold-Ablit](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold-Ablit)(192 赞)
- [neko-legends/GLM-5.3-Flash-Uncensored-EXL3](https://huggingface.co/neko-legends/GLM-5.3-Flash-Uncensored-EXL3)(60 赞)

在 Hugging Face 上申请访问后,用 `fetch_headers.py` + `check_glm.py` 重跑即可。

## 结果:Maya 读不了(及原因)

| 仓库 / 文件 | 原因 |
|---|---|
| marcorez8/…-Heretic-V1-UD-IQ4_XS-F16 | 8 个 down 专家是 F16 |
| MorinoNushi Heretic LoRA V1–V3、GCSA-AiLab Abliterated-LoRA、mrfakename `abliteration-lora` | LoRA adapter;GLM 的 `--ablate` 只收 control vector |
| Solstice-AI/GLM-5.3-Flash-UNCENSORED-GGUF | 仓库里没有主模型,只有 mmproj 和 DFlash2 草稿模型 |
| orcarouter / dealignai 的 FP8(343 / 199 赞)、各 NVFP4、MLX、AWQ、W4A16 | 不是 Maya 能直接读的格式,需要自己量化成 GGUF 或 EXL3 |

## 怎么选

1. **最省事:** 用 Maya 自己的量化(Maya-XS/S/M/L),setup 会下载拒答方向,需要时打开 Refusal ablation
   开关或在请求里加 `"ablate": true`。不用下新权重,关掉就是原模型。
2. **权重层面、Maya 内置:** Maya-M-Derisked(116 GB,`--model glm-maya-m-derisked`),setup 直接下载并校验。
3. **权重层面、更小、在 Maya 上测过:** ahmed22xa Heretic-Maya-2bit(73.5 GB)。
4. **尺寸选择多:** huihui-ai(93–292 GB 共 10 档)或 BoldingBuilds 的 orcarouter imatrix 版本(97–134 GB,
   有基准数据)。
5. **NVIDIA 上用 EXL3:** MikeRoz 的 orcarouter 系列(2.51 / 3.05 / 4.05 bpw),或 Mia-AiLab 的 Derisked 4bpw。

内存参考 `docs/MEMORY.md`:GLM-5.3-Flash 的"整个模型"约等于文件大小加约 7 GB,推荐的显存加内存还要再多一些
(例如 Maya-S 文件 97 GB,推荐 128 GB)。

## 局限

- 只看文件头:不检查数值是否正确、张量形状是否与原版一致、分片能否完整下载。
- 判定是对 Maya 加载规则的复刻,最终以 `./maya.sh --setup --gguf-dir` / `--model-dir` 和实际加载为准。
- 去限制效果和质量的数字都来自各仓库作者,测试方法不同,不能直接比较。
- 点赞/下载数会随时间变化。
