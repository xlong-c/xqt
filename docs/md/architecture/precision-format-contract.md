# Precision Format Contract

本文定义 XQT 中数值格式、量化 scale 和权重 code packing 的共享描述边界。格式注册位于 `xqt/contracts/precision_format.py`，整数子字节编码位于 `xqt/contracts/packing_int4.py`，标准 MXFP4/MXFP8 的值与 E8M0 byte 编解码位于 `xqt/contracts/mxfp.py`。

## 分层

`PrecisionFormatSpec` 描述数值表示本身：格式族、bit 宽、编码名、逻辑 dtype、canonical 存储容器、指数/尾数宽度、有限最大值和特殊值编码。FP8 tensor contract 的 canonical artifact 是原始 `uint8` 字节，逻辑 Torch dtype 从同一规格取得。scale 的 `dtype` 描述逻辑编码，`storage_dtype` 描述当前 contract 中 scale tensor 的实际容器。PyTorch GEMM packed-weight builder 会检查权重、scale 和 global scale 容器 dtype 必须可由 PyTorch 表示，并与格式描述一致。

整数格式可从 `integer_range` 取得逻辑 code 范围；FP4-family 的 E2M1 格式还共享一份 16-code value table。零点能力属于数值格式元数据，实际是否选用仍由量化 contract 决定。

`ScaleFormatSpec` 只记录 scale 的数值编码和默认粒度。实际 scale 张量形状、权重/激活轴、校准来源、group size 覆盖值仍由量化 scheme 或 artifact metadata 提供。

格式声明固定 block size 时，weight quantization contract 会校验粒度与 group size 是否吻合；模型维度的 padding 和 scale tensor shape 仍由量化/packing contract 校验。

`PackingFormatSpec` 描述一个子字节 code packing 单元，包括每个 code 的位宽、单元内 code 数、字节数、code 编码、顺序和 padding code。`PrecisionFormatSpec.storage_bytes_for()` / `padding_values_for()` 为 byte-aligned 格式和声明了 canonical packer 的格式提供统一查询；缺少物理 packing 描述的非 byte-aligned 格式会显式拒绝推算。`encode_integer_codes` / `decode_integer_codes` 处理逻辑整数与 unsigned code 的映射；`pack_subbyte_codes` / `unpack_subbyte_codes` 只处理位流；`pack_subbyte_values` / `unpack_subbyte_values` 组合整数映射与 canonical packing。FP4 等浮点格式仍由量化器生成 code，再调用 raw-code packer。packing 描述 canonical code stream，不描述矩阵转置、tile swizzle、backend interleave、分片或 kernel 专用 layout；这些仍由 `PackedWeightMetadata.storage_layout`、`pack_version` 和 backend contract 持有。

```text
PrecisionFormatSpec   数值 code 是什么
ScaleFormatSpec       scale 如何表示、默认覆盖多少 code
PackingFormatSpec     code 如何装进字节
QuantScheme / QuantSpec
                      本次量化选择什么粒度、来源和计算语义
PackedWeightMetadata  矩阵如何布局、填充、分片以及由哪个版本打包
component capability  目标组件、设备和 kernel 是否能执行
```

格式注册不代表 quantizer、runtime 或 kernel 已实现。KV cache 当前仍只接受已实现的 INT4/INT8 路径。

`QuantScheme`、GEMM `QuantSpec`、`PackedWeightMetadata`、KV spec、FP4/FP8 tensor contract、AWQ/GPTQ weight-only storage 和 W4 storage 都通过该 registry 读取格式信息。`PrecisionPolicy` 也用 registry 统一格式别名，但保留独立的 kernel precision-intent allowlist；新格式不会因注册而自动进入 kernel dispatch。

`fp8` 只保留为 `PrecisionPolicy` 的宽泛执行意图。量化 scheme、tensor contract 和 packed artifact 必须选择具体的 `fp8_e4m3` 或 `fp8_e5m2`。

## 内置语义

| 格式 | 数值编码 | scale 描述 | canonical code packing |
| --- | --- | --- | --- |
| `fp16` | IEEE binary16 | 无 | 1 value / 2 bytes |
| `bf16` | bfloat16 | 无 | 1 value / 2 bytes |
| `int2` | signed integer code | 外部量化 scale | 4 codes / 1 byte |
| `int3` | signed integer code | 外部量化 scale | 8 codes / 3 bytes |
| `int4` | two's-complement code | 外部量化 scale | low nibble first |
| `uint4` | unsigned integer code | 外部量化 scale | low nibble first |
| `int8` | two's-complement code | 外部量化 scale | 1 code / 1 byte |
| `uint8` | unsigned integer code | 外部量化 scale | 1 code / 1 byte |
| `fp8_e4m3` | E4M3FN, max finite 448 | 由量化 contract 指定 | 1 code / 1 uint8 byte |
| `fp8_e5m2` | E5M2, max finite 57344 | 由量化 contract 指定 | 1 code / 1 uint8 byte |
| `fp4` | E2M1 | groupwise FP32 scale | low nibble first |
| `nvfp4` | E2M1 | 16-code block E4M3 scale + FP32 global scale | low nibble first |
| `mxfp4` | E2M1 | 32-code block E8M0, stored as exponent `uint8` | low nibble first |
| `mxfp8` | E4M3FN | 32-code block E8M0, stored as exponent `uint8` | byte-aligned `uint8` |
| `mxfp6` | format-tagged 6-bit microscaled value | 32-code block E8M0, stored as exponent `uint8` | backend-specific |

`fp4`、`nvfp4`、`mxfp4` 是不同的量化格式，不能相互别名。当前通用 MXFP6 描述刻意不声明 E/M 位拆分或 canonical packer；增加相应实现时由组件明确补足，不从名字推断物理布局。`mxfp4` 与 `mxfp8` 的 E8M0 scale 使用原始指数 byte；byte `0` 到 `254` 分别表示 `2**-127` 到 `2**127`，byte `255` 表示 NaN。全零 block 也保存最小正 scale，value codes 仍为零。

FP8 的 NaN / infinity 编码也属于格式描述：E4M3FN 使用 canonical NaN 且不表示 infinity，E5M2 使用 IEEE NaN / infinity。FP8 adapter 从 registry 构造 Torch-facing dtype 与 wire metadata，避免重复维护这些数值事实。

MXFP 格式描述表达标准编码及固定 32-value scale block。`QuantScheme`、GEMM `QuantSpec` 和标准 packed artifact 会校验这个固定 block size。策略 `w4a16_mxfp4` / `w8a16_mxfp8` 决定具体格式；显式 `format_name` 或 `precision` 必须与策略一致，`block_size` / `group_size` 必须为 32，否则量化器报错。`MXFPStandardWeightOnlyLinear` 与 `quantize_with_mxfp_standard()` 使用 E2M1 nibble 或 E4M3FN byte，以及真实 E8M0 scale byte。K 尾部补零到 32 的倍数，scale shape 为 `[N, padded_K / 32]`。

标准 artifact 的 reference forward 会解码后执行 Linear。旧 `MXFPWeightOnlyLinear` 与 `FP4DynamicLinear` 的 MXFP4 权重路径仍是 signed integer 加 FP32 block scale 的实验近似，保留 `format_contract="approximation"`，不能作为标准 MXFP artifact。当前旧 Triton MXFP GEMM 和 TileLang signed-INT4 GEMM 不兼容标准 E2M1/E4M3/E8M0 storage，因此不用于标准 artifact dispatch；在对应 kernel ABI 实现前使用 dense reference/materialization。

## 调用与扩展

```python
from xqt.contracts import (
    PrecisionFormatSpec,
    ScaleFormatSpec,
    PackingFormatSpec,
    register_precision_format,
    resolve_precision_format,
)

register_precision_format(
    PrecisionFormatSpec(
        name="vendor_fp4",
        family="microscaled_float",
        bits=4,
        encoding="vendor_e2m1",
        storage_dtype="uint8",
        signed=True,
        exponent_bits=2,
        mantissa_bits=1,
        scale=ScaleFormatSpec("vendor_scale", "uint8", "blockwise", 32),
        packing=PackingFormatSpec(4, 2, 1, "vendor_fp4_code"),
        requires_weight_scale=True,
    ),
    aliases=("vfp4",),
)

fmt = resolve_precision_format("vfp4")
assert fmt.name == "vendor_fp4"
```

自定义格式需先注册，再交给 `QuantScheme`、GEMM `QuantSpec` 或 `PackedWeightMetadata`。若它需要量化 scheme 路由，应显式设置 `quant_scheme_supported=True`；如果还需要执行支持，则还必须分别注册或实现对应组件能力。`pack_subbyte_codes` 接受已经编码为无符号 code 的张量，只处理位流，不推断量化值到 code 的映射。

自定义格式注册是进程级的。加载包含自定义 dtype 名称的配置或 metadata 前，必须先导入对应格式插件。
