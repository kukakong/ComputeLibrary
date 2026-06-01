# Arm Compute Library (ACL) - Code Wiki

## 目录
1. [项目概述](#1-项目概述)
2. [项目架构](#2-项目架构)
3. [主要模块职责](#3-主要模块职责)
4. [关键类与函数说明](#4-关键类与函数说明)
5. [依赖关系](#5-依赖关系)
6. [项目运行方式](#6-项目运行方式)
7. [数据类型与枚举](#7-数据类型与枚举)
8. [扩展阅读](#8-扩展阅读)

---

## 1. 项目概述

### 1.1 项目简介

**Arm Compute Library (ACL)** 是一个由Arm开发的低级机器学习函数集合，专门针对以下架构进行优化：
- Arm Cortex-A 处理器系列（使用 Neon 技术）
- Arm Neoverse 处理器系列
- Arm Mali GPU 系列
- Arm Cortex-R 处理器系列（Armv8-R AArch64架构）

### 1.2 核心特性

| 特性 | 描述 |
|------|------|
| 开源许可 | MIT许可证 |
| 函数数量 | 超过100个机器学习函数（CPU和GPU） |
| 卷积算法 | GEMM、Winograd、FFT、Direct、Indirect-GEMM |
| 数据类型 | FP32、FP16、INT8、UINT8、BFLOAT16 |
| 优化技术 | 内核融合、快速数学、纹理利用 |
| 架构支持 | SVE、SVE2、SME2 |

### 1.3 支持的系统

- Android
- Linux
- macOS
- Bare Metal
- Tizen
- QNX (实验性)
- FreeBSD (实验性)
- OpenBSD (实验性)

---

## 2. 项目架构

### 2.1 目录结构

```
/workspace/
├── arm_compute/          # 公共头文件（API定义）
│   ├── core/             # 核心接口定义
│   ├── function_info/    # 函数参数信息类
│   ├── graph/            # 图计算框架
│   └── runtime/          # 运行时接口
├── src/                  # 源代码实现
│   ├── c/                # C API实现
│   ├── common/           # 通用工具
│   ├── core/             # 核心实现
│   ├── cpu/              # CPU后端实现
│   ├── gpu/              # GPU (OpenCL) 后端实现
│   ├── graph/            # 图计算实现
│   └── runtime/          # 运行时实现
├── support/              # 支持库（Bfloat16、Half等）
├── include/              # 第三方头文件
│   ├── CL/               # OpenCL头文件
│   ├── half/             # Half精度浮点库
│   └── libnpy/           # NumPy文件支持
├── tests/                # 测试框架
├── examples/             # 示例程序
├── docs/                 # 文档
├── cmake/                # CMake配置
├── scripts/              # 辅助脚本
├── utils/                # 实用工具
└── third_party/          # 第三方依赖
    └── kleidiai/         # KleidiAI库
```

### 2.2 架构层次图

```
┌─────────────────────────────────────────────────────────────┐
│                    应用层 (Examples)                          │
├─────────────────────────────────────────────────────────────┤
│                    图计算层 (Graph)                           │
│    GraphBuilder → GraphManager → PassManager → Workload      │
├─────────────────────────────────────────────────────────────┤
│                    运行时层 (Runtime)                         │
│    Scheduler → MemoryManager → TensorAllocator → Functions   │
├─────────────────────────────────────────────────────────────┤
│                    算子层 (Kernels)                           │
│         CPU Kernels              │        GPU Kernels        │
│    (NEON/SVE/SVE2/SME2)         │      (OpenCL)             │
├─────────────────────────────────────────────────────────────┤
│                    核心层 (Core)                              │
│    ITensor → ITensorInfo → Window → Coordinates             │
├─────────────────────────────────────────────────────────────┤
│                    支持层 (Support)                           │
│    Bfloat16 → Half → Traits → Math Utils                     │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. 主要模块职责

### 3.1 核心模块 (arm_compute/core)

核心模块定义了库的基础数据结构和接口：

| 文件 | 职责 |
|------|------|
| `ITensor.h` | 张量接口，提供CPU张量的抽象 |
| `ITensorInfo.h` | 张量元数据接口（形状、数据类型、内存布局） |
| `TensorShape.h` | 张量形状定义 |
| `TensorInfo.h` | 张量信息具体实现 |
| `Window.h` | 迭代窗口，用于并行计算 |
| `Coordinates.h` | 坐标系统 |
| `Types.h` | 核心类型定义（枚举、结构体） |
| `Error.h` | 错误处理宏 |
| `Version.h` | 版本信息 |

### 3.2 运行时模块 (arm_compute/runtime)

运行时模块管理计算资源的调度和内存：

| 文件 | 职责 |
|------|------|
| `IFunction.h` | 函数基类接口 |
| `IScheduler.h` | 调度器接口，管理多线程执行 |
| `IMemoryManager.h` | 内存管理器接口 |
| `Tensor.h` | 运行时张量实现 |
| `TensorAllocator.h` | 张量内存分配器 |
| `Allocator.h` | 通用内存分配器 |
| `Scheduler.h` | 默认调度器实现 |
| `MemoryManagerOnDemand.h` | 按需内存管理器 |

### 3.3 图计算模块 (arm_compute/graph)

图计算模块提供高级图构建和执行能力：

| 文件 | 职责 |
|------|------|
| `Graph.h` | 计算图表示，管理节点和边 |
| `GraphBuilder.h` | 图构建器，简化图创建 |
| `GraphContext.h` | 图上下文，管理执行环境 |
| `GraphManager.h` | 图管理器，处理图的优化和执行 |
| `INode.h` | 节点接口 |
| `PassManager.h` | 优化遍管理 |
| `Workload.h` | 工作负载表示 |
| `Tensor.h` | 图张量 |

### 3.4 函数信息模块 (arm_compute/function_info)

函数信息模块定义各算子的参数：

| 文件 | 职责 |
|------|------|
| `ActivationLayerInfo.h` | 激活层参数 |
| `ConvolutionInfo.h` | 卷积参数 |
| `GEMMInfo.h` | GEMM参数 |
| `FullyConnectedLayerInfo.h` | 全连接层参数 |
| `MatMulInfo.h` | 矩阵乘法参数 |
| `ScatterInfo.h` | Scatter操作参数 |

### 3.5 CPU后端模块 (src/cpu)

CPU后端实现所有CPU算子：

| 子模块 | 职责 |
|--------|------|
| `kernels/` | CPU内核实现（NEON/SVE/SVE2/SME2优化） |
| `operators/` | CPU算子封装 |
| `CpuContext.h` | CPU上下文 |
| `CpuQueue.h` | CPU命令队列 |
| `CpuTensor.h` | CPU张量 |

### 3.6 GPU后端模块 (src/gpu/cl)

GPU后端实现OpenCL算子：

| 子模块 | 职责 |
|--------|------|
| `kernels/` | OpenCL内核实现 |
| `ClContext.h` | OpenCL上下文 |
| `ClQueue.h` | OpenCL命令队列 |
| `ClTensor.h` | OpenCL张量 |

---

## 4. 关键类与函数说明

### 4.1 ITensor 类

**位置**: [arm_compute/core/ITensor.h](arm_compute/core/ITensor.h)

**描述**: CPU张量的基础接口类

```cpp
class ITensor
{
public:
    // 获取张量元数据
    virtual ITensorInfo *info() const = 0;
    virtual ITensorInfo *info() = 0;
    
    // 获取CPU内存指针
    virtual uint8_t *buffer() const = 0;
    
    // 获取指定坐标的元素指针
    inline uint8_t *ptr_to_element(const Coordinates &id) const;
    
    // 从另一个张量复制内容
    void copy_from(const ITensor &src);
    
    // 打印张量
    void print(std::ostream &s, IOFormatInfo io_fmt = IOFormatInfo()) const;
    
    // 使用标记
    bool is_used() const;
    void mark_as_unused() const;
    void mark_as_used() const;
};
```

### 4.2 IFunction 类

**位置**: [arm_compute/runtime/IFunction.h](arm_compute/runtime/IFunction.h)

**描述**: 所有计算函数的基类

```cpp
class IFunction
{
public:
    virtual ~IFunction() = default;
    
    // 执行函数
    // CPU: 多线程执行可并行化的内核
    // GPU: 将内核入队到OpenCL队列
    virtual void run() = 0;
    
    // 准备函数执行（一次性预处理）
    virtual void prepare() { }
};
```

### 4.3 IScheduler 类

**位置**: [arm_compute/runtime/IScheduler.h](arm_compute/runtime/IScheduler.h)

**描述**: 调度器接口，管理内核的多线程执行

```cpp
class IScheduler
{
public:
    // 调度策略
    enum class StrategyHint {
        STATIC,   // 静态均匀分割
        DYNAMIC,  // 动态桶式分割
    };
    
    // 设置线程数
    virtual void set_num_threads(unsigned int num_threads) = 0;
    
    // 获取线程数
    virtual unsigned int num_threads() const = 0;
    
    // 调度内核执行
    virtual void schedule(ICPPKernel *kernel, const Hints &hints) = 0;
    
    // 执行操作
    virtual void schedule_op(ICPPKernel *kernel, const Hints &hints, 
                            const Window &window, ITensorPack &tensors) = 0;
    
    // 获取CPU信息
    CPUInfo &cpu_info();
};
```

### 4.4 Graph 类

**位置**: [arm_compute/graph/Graph.h](arm_compute/graph/Graph.h)

**描述**: 多源多汇有向图的表示

```cpp
class Graph final
{
public:
    // 构造函数
    Graph(GraphID id, std::string name);
    
    // 添加节点
    template <typename NT, typename... Ts>
    NodeID add_node(Ts &&...args);
    
    // 移除节点
    bool remove_node(NodeID nid);
    
    // 添加连接
    EdgeID add_connection(NodeID source, size_t source_idx, 
                         NodeID sink, size_t sink_idx);
    
    // 移除连接
    bool remove_connection(EdgeID eid);
    
    // 访问器
    std::string name() const;
    GraphID id() const;
    const std::vector<std::unique_ptr<INode>> &nodes() const;
    const std::vector<std::unique_ptr<Edge>> &edges() const;
    const std::vector<std::unique_ptr<Tensor>> &tensors() const;
};
```

### 4.5 IMemoryManager 类

**位置**: [arm_compute/runtime/IMemoryManager.h](arm_compute/runtime/IMemoryManager.h)

**描述**: 内存管理器接口

```cpp
class IMemoryManager
{
public:
    virtual ~IMemoryManager() = default;
    
    // 获取生命周期管理器
    virtual ILifetimeManager *lifetime_manager() = 0;
    
    // 获取池管理器
    virtual IPoolManager *pool_manager() = 0;
    
    // 填充内存池
    virtual void populate(IAllocator &allocator, size_t num_pools) = 0;
    
    // 清除内存池
    virtual void clear() = 0;
};
```

### 4.6 主要算子函数

#### 激活层 (Activation Layer)

**C API**: `AclActivation()`
**C++ API**: `NEActivationLayer`, `CLActivationLayer`

支持的激活函数：
- Identity: f(x) = x
- Logistic: f(x) = 1/(1+e^(-x))
- Tanh: f(x) = a·tanh(b·x)
- ReLU: f(x) = max(0, x)
- Bounded ReLU: f(x) = min(a, max(0, x))
- Leaky ReLU
- Soft ReLU: f(x) = log(1+e^x)
- Abs: f(x) = |x|
- Square: f(x) = x²
- Sqrt: f(x) = √x
- Linear: f(x) = ax + b
- Hard Swish

#### 卷积层 (Convolution Layer)

**实现方式**:
- GEMM卷积: `NEGEMMConvolutionLayer`, `CLGEMMConvolutionLayer`
- 直接卷积: `NEDirectConvolutionLayer`, `CLDirectConvolutionLayer`
- Winograd卷积: `NEWinogradConvolutionLayer`, `CLWinogradConvolutionLayer`
- FFT卷积: `NEFFTConvolutionLayer`
- 间接卷积: `CLIndirectConvolutionLayer`

#### 池化层 (Pooling Layer)

**类型**: Max, Avg, L2
**API**: `NEPoolingLayer`, `CLPoolingLayer`

#### 全连接层 (Fully Connected Layer)

**API**: `NEFullyConnectedLayer`, `CLFullyConnectedLayer`

#### GEMM (General Matrix Multiply)

**API**: `NEGEMM`, `CLGEMM`
**优化**: 支持多种内核变体（hybrid、interleaved、reshaped）

---

## 5. 依赖关系

### 5.1 外部依赖

| 依赖 | 版本/来源 | 许可证 | 用途 |
|------|-----------|--------|------|
| OpenCL | Khronos | Apache-2.0 | GPU计算 |
| half | MIT | MIT | 半精度浮点 |
| libnpy | MIT | MIT | NumPy文件I/O |
| stb | MIT/Public Domain | MIT | 图像加载 |
| KleidiAI | Arm | Apache-2.0 | 微内核优化 |
| GoogleTest | Google | BSD-3-Clause | 测试框架 |
| Benchmark | Google | Apache-2.0 | 性能测试 |

### 5.2 内部模块依赖图

```
┌──────────────┐
│   Examples   │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│    Graph     │◄─────────────────┐
└──────┬───────┘                  │
       │                          │
       ▼                          │
┌──────────────┐                  │
│   Runtime    │                  │
└──────┬───────┘                  │
       │                          │
       ├──────────┬───────────────┤
       ▼          ▼               │
┌──────────┐ ┌──────────┐         │
│   CPU    │ │   GPU    │         │
│  Backend │ │  Backend │         │
└────┬─────┘ └────┬─────┘         │
     │            │               │
     └─────┬──────┘               │
           ▼                      │
     ┌──────────────┐             │
     │    Core      │─────────────┘
     └──────┬───────┘
            │
            ▼
     ┌──────────────┐
     │   Support    │
     └──────────────┘
```

### 5.3 构建依赖

- CMake >= 3.13
- C++14 编译器 (GCC/Clang)
- OpenMP (可选)
- SCons (替代构建系统)
- Bazel (实验性)

---

## 6. 项目运行方式

### 6.1 构建方式

#### 使用CMake构建

```bash
# 配置项目
cmake -B build \
    -DARM_COMPUTE_BUILD_EXAMPLES=ON \
    -DARM_COMPUTE_BUILD_TESTING=ON \
    -DARM_COMPUTE_BUILD_SHARED_LIB=ON \
    -DARM_COMPUTE_ENABLE_OPENMP=ON \
    -DACL_MULTI_ISA=ON

# 构建
cmake --build build -j$(nproc)

# 安装
cmake --install build
```

#### 构建选项说明

| 选项 | 默认值 | 描述 |
|------|--------|------|
| `ARM_COMPUTE_BUILD_EXAMPLES` | OFF | 构建示例程序 |
| `ARM_COMPUTE_BUILD_SHARED_LIB` | ON | 构建共享库 |
| `ARM_COMPUTE_BUILD_TESTING` | OFF | 构建测试 |
| `ARM_COMPUTE_ENABLE_ASSERTS` | OFF | 启用断言 |
| `ARM_COMPUTE_ENABLE_LOGGING` | OFF | 启用日志 |
| `ARM_COMPUTE_ENABLE_OPENMP` | ON | 启用OpenMP |
| `ACL_MULTI_ISA` | ON | 多ISA构建 |
| `ACL_ARCH_ISA` | armv8.6-a | 目标架构 |
| `ACL_BUILD_SVE` | OFF | 启用SVE支持 |
| `ACL_BUILD_SVE2` | OFF | 启用SVE2支持 |

#### 使用SCons构建

```bash
scons build_dir=build \
    examples=1 \
    tests=1 \
    openmp=1 \
    arch=armv8.2-a
```

### 6.2 库目标

构建生成以下库：

| 库名称 | 描述 |
|--------|------|
| `arm_compute` | 核心计算库 |
| `arm_compute_graph` | 图计算库 |
| `arm_compute_core` | 核心对象库 |
| `arm_compute_core_fp16` | FP16优化核心 |
| `arm_compute_sve` | SVE优化内核 |
| `arm_compute_sve2` | SVE2优化内核 |

### 6.3 运行示例

```bash
# 运行AlexNet图示例
./build/examples/graph_alexnet

# 运行NEON GEMM示例
./build/examples/neon_sgemm

# 运行验证测试
./build/arm_compute_validation

# 运行性能测试
./build/arm_compute_benchmark
```

### 6.4 使用库进行开发

#### CMake集成

```cmake
find_package(ArmCompute REQUIRED)

target_link_libraries(your_target 
    ArmCompute::Core 
    ArmCompute::Graph
)
```

#### 基本使用示例

```cpp
#include "arm_compute/core/Types.h"
#include "arm_compute/runtime/NEON/NEFunctions.h"

using namespace arm_compute;

int main() {
    // 创建张量
    Tensor src, dst;
    
    // 初始化张量信息
    src.allocator()->init(TensorInfo(TensorShape(256U, 256U), 1, DataType::F32));
    dst.allocator()->init(TensorInfo(TensorShape(256U, 256U), 1, DataType::F32));
    
    // 分配内存
    src.allocator()->allocate();
    dst.allocator()->allocate();
    
    // 创建并配置函数
    NECopy copy;
    copy.configure(&src, &dst);
    
    // 执行
    copy.run();
    
    return 0;
}
```

---

## 7. 数据类型与枚举

### 7.1 数据类型 (DataType)

```cpp
enum class DataType {
    UNKNOWN,       // 未知类型
    S8,            // 有符号8位整数
    U8,            // 无符号8位整数
    S16,           // 有符号16位整数
    U16,           // 无符号16位整数
    S32,           // 有符号32位整数
    U32,           // 无符号32位整数
    S64,           // 有符号64位整数
    U64,           // 无符号64位整数
    BFLOAT16,      // Brain Float 16
    F16,           // IEEE Half Precision
    F32,           // IEEE Single Precision
    F64,           // IEEE Double Precision
    SIZET,         // size_t
    QASYMM8,       // 量化非对称U8
    QASYMM8_SIGNED,// 量化非对称S8
    QSYMM8,        // 量化对称S8
    QSYMM8_PER_CHANNEL, // 每通道量化对称S8
    QSYMM16,       // 量化对称S16
    QASYMM16,      // 量化非对称S16
};
```

### 7.2 数据布局 (DataLayout)

```cpp
enum class DataLayout {
    UNKNOWN,  // 未知布局
    NHWC,     // Batch, Height, Width, Channel
    NCHW,     // Batch, Channel, Height, Width
};
```

### 7.3 卷积方法 (ConvolutionMethod)

```cpp
enum class ConvolutionMethod {
    GEMM,        // GEMM卷积
    GEMM_CONV2D, // 直接2D GEMM卷积
    DIRECT,      // 直接卷积
    INDIRECT,    // 间接卷积
    WINOGRAD,    // Winograd卷积
    FFT          // FFT卷积
};
```

### 7.4 池化类型 (PoolingType)

```cpp
enum class PoolingType {
    MAX,  // 最大池化
    AVG,  // 平均池化
    L2    // L2池化
};
```

### 7.5 激活函数类型 (ActivationFunction)

```cpp
enum class ActivationFunction {
    IDENTITY,
    LOGISTIC,
    TANH,
    RELU,
    BOUNDED_RELU,
    LOWER_UPPER_BOUNDED_RELU,
    LEAKY_RELU,
    SOFT_RELU,
    ELU,
    ABS,
    LINEAR,
    SQUARED_DIFF,
    SQUARE,
    SQRT,
    INVERSE_SQRT,
    EXP,
    GELU,
    HARD_SWISH,
    SIGMOID,
    LOG,
    SIN,
    COS,
    TAN,
    ASIN,
    ACOS,
    ATAN,
    NEG,
    FLOOR,
    CEIL,
    ROUND,
    RSQRT,
    PRELU,
    SWISH,
    UNDEFINED
};
```

---

## 8. 扩展阅读

### 8.1 官方文档

- 官方文档: https://artificial-intelligence.sites.arm.com/computelibrary/latest/index.xhtml
- 构建指南: https://artificial-intelligence.sites.arm.com/computelibrary/latest/how_to_build.xhtml
- 贡献指南: https://artificial-intelligence.sites.arm.com/computelibrary/latest/contribution_guidelines.xhtml

### 8.2 相关资源

- GitHub仓库: https://github.com/ARM-software/ComputeLibrary
- 发布版本: https://github.com/ARM-software/ComputeLibrary/releases
- 邮件列表: acl-dev@lists.linaro.org

### 8.3 教程与演讲

- [在Raspberry Pi上运行AlexNet](https://community.arm.com/processors/b/blog/posts/running-alexnet-on-raspberry-pi-with-compute-library)
- [Winograd算法优化CNN](https://www.embedded-vision.com/platinum-members/arm/embedded-vision-training/videos/pages/may-2018-embedded-vision-summit-iodice)
- [SGEMM和FFT加速深度学习](https://www.embedded-vision.com/platinum-members/arm/embedded-vision-training/videos/pages/may-2016-embedded-vision-summit-iodice)

---

## 附录A: 支持的算子列表

### CPU算子 (NEON)

| 算子 | 类名 |
|------|------|
| 激活 | `NEActivationLayer` |
| 加法 | `NEArithmeticAddition` |
| 减法 | `NEArithmeticSubtraction` |
| 批归一化 | `NEBatchNormalizationLayer` |
| 位运算 | `NEBitwiseAnd/Or/Xor/Not` |
| 类型转换 | `NECast` |
| 通道混洗 | `NEChannelShuffleLayer` |
| 拼接 | `NEConcatenateLayer` |
| 卷积 | `NEConvolutionLayer` |
| 复制 | `NECopy` |
| 反卷积 | `NEDeconvolutionLayer` |
| 深度转换 | `NEDepthConvertLayer` |
| 深度可分离卷积 | `NEDepthwiseConvolutionLayer` |
| 反量化 | `NEDequantizationLayer` |
| 直接卷积 | `NEDirectConvolutionLayer` |
| 逐元素运算 | `NEElementwiseOperations` |
| FFT | `NEFFT1D/2D` |
| 填充 | `NEFill` |
| 展平 | `NEFlattenLayer` |
| 全连接 | `NEFullyConnectedLayer` |
| GEMM | `NEGEMM` |
| Gather | `NEGather` |
| 实例归一化 | `NEInstanceNormalizationLayer` |
| L2归一化 | `NEL2NormalizeLayer` |
| LSTM | `NELSTMLayer` |
| 矩阵乘法 | `NEMatMul` |
| 池化 | `NEPoolingLayer` |
| 填充 | `NEPadLayer` |
| 置换 | `NEPermute` |
| 像素乘法 | `NEPixelWiseMultiplication` |
| 量化 | `NEQuantizationLayer` |
| 归约 | `NEReductionOperation` |
| 重塑 | `NEReshapeLayer` |
| 缩放 | `NEScale` |
| Scatter | `NEScatter` |
| 切片 | `NESlice` |
| Softmax | `NESoftmaxLayer` |
| 分割 | `NESplit` |
| 转置 | `NETranspose` |

### GPU算子 (OpenCL)

GPU算子与CPU算子类似，使用`CL`前缀替代`NE`前缀。

---

## 附录B: 文件统计

| 类型 | 数量 |
|------|------|
| 头文件 (.h/.hpp) | ~500+ |
| 源文件 (.cpp) | ~1000+ |
| 汇编文件 (.S) | ~100+ |
| 示例程序 | ~30 |
| 测试文件 | ~200+ |

---

*文档生成时间: 2026-06-01*
*版本: 基于最新main分支*
