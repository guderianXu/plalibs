# 大图与实图 CUDA 基准

工具使用 PlaMatch 自有解码器和 PlaMatrix 公开 Tensor API。无需 OpenCV、第三方解码库或直接 GPU SDK。
构建入口为 `windows-plamatrix-cuda-release`，可执行文件位于该构建树的 `Release/`。

## 单个案例

在 PlaMatch 根目录执行：

```powershell
cmake --preset windows-plamatrix-cuda-release
cmake --build --preset windows-plamatrix-cuda-release --parallel 8
.\build\windows-plamatrix-cuda-release\Release\plamatch_scale_benchmark.exe --size 4096 --algorithm both --repeat 2 --max-keypoints 4000
.\build\windows-plamatrix-cuda-release\Release\plamatch_scale_benchmark.exe --first ../../testData/rpc_stereo_pair/Images/img_01.tif --second ../../testData/rpc_stereo_pair/Images/img_02.tif --algorithm both --repeat 2 --max-keypoints 4000
```

- `--size` 默认 1024。指定 `--algorithm hct --execution cpu` 时可测 64..8192，其余组合支持 64..4096。合成图使用固定种子，次图平移 +3/+2 像素。六档 CPU 对照见[并发与内存报告](HCT_CPU_CONCURRENT.md)、[缓存与描述子测试报告](HCT_CPU_CACHE.md)及[大图测试](HCT_CPU_LARGE_SCALE.md)。
- 合成图每个 Gaussian blob 只计算 8σ 范围，生成成本随像素数近似线性增长。
  它是独立的大图夹具，没有替换原小图 golden 输入。
- 实图通过 `--first/--second` 成对指定，保持原尺寸、原像素方向，不缩放、不做几何变换。
- 默认 `--execution gpu`，显式 GPU 请求失败时返回错误；`cpu` 是标量 CPU 算法。
- 默认两种算法均限制为 4000 个输出特征，便于控制匹配工作量。**这不是 HCT 库默认值**，
  HCT 默认 40000，SIFT 默认 4000。`--max-keypoints 40000` 可单独测试 HCT 默认上限。
- 特征上限不保证检测/方向阶段只处理这些点。尤其 SIFT 在方向展开后才限制最终特征数。
- `--repeat 2` 表示一次 run=0 和两次热运行。每轮重新提取两幅图、重新匹配，不缓存特征结果。
  `--algorithm hct` 或 `sift` 单独启动进程，才便于分别观察两种算法的首次设备初始化。
- 每轮核对覆盖关键点全部字段、描述子元素、匹配身份/距离/顺序及统计的 FNV-1a 校验码。
  不稳定时进程失败；校验码不是实图匹配质量的几何真值。

## CSV 指标边界

| 字段 | 含义 |
|---|---|
| extract_a_ms / extract_b_ms | 单图公开提取 API 的完成耗时，含主机校验、公开输入上传和特征导出 |
| match_ms | 公开像对匹配耗时；HCT 还包含构造两个 HctIndex、拥有型特征复制和索引准备 |
| pair_ms | 当轮两次提取及匹配的完整墙钟时间，排除 CSV 和校验码生成 |
| images_per_second | 2000/pair_ms；热态顺序重提取/匹配吞吐，没有跨图重叠或持久设备特征缓存 |
| upload_api_ms / download_api_ms | 公开数据边界的 Tensor.to API 墙钟累计，含调用内分配/检查/等待；不是纯 DMA |
| upload_bytes / download_bytes | 上述边界传输的逻辑字节；CPU 同设备复制不计作 GPU 传输 |
| decode_or_generate_ms | 本进程预先解码两幅实图或生成合成像对的时间；只测一次，不重复计入热运行 |
| translation_correct | 合成图中位移误差 <0.75 像素的匹配数；实图为 NA，不虚构正确率 |
| checksum | 同一原生构建环境下的输出校验码，不作为跨平台文件格式 |

输入图像常驻主机内存后循环处理，因此热吞吐不等于包含磁盘 IO/解码、许多不同照片的完整工程吞吐。
边界传输统计没有计入每个常量、索引元数据、校验状态的内部传输；完整传输需使用下述追踪。

## 串行测量及版本比较

Python 使用 PlaScan 根目录 `.venv`；编排和分析脚本本身仅依赖 Python 标准库。
每次使用一个新的输出目录，工具拒绝覆盖已有实验。

```powershell
& ../../.venv/Scripts/python.exe -B benchmarks/run_scale_benchmarks.py --exe build/windows-plamatrix-cuda-release/Release/plamatch_scale_benchmark.exe --output-dir build/tmp/my-scale-run --repeat 2 --real-pair ../../testData/rpc_stereo_pair/Images/img_01.tif ../../testData/rpc_stereo_pair/Images/img_02.tif
```

默认测试 1024/2048/4096 两种算法，每个案例独立进程。输出包含保存的程序、SHA-256、原始 CSV、stderr 和配置。
`--sizes` 后不跟尺寸可只测试实图；必须提供至少一个尺寸或像对。

使用 `--compare-exe` 指定预先保存的旧程序，每个案例按旧、新、新、旧交错运行：

```powershell
& ../../.venv/Scripts/python.exe -B benchmarks/run_scale_benchmarks.py --exe build/windows-plamatrix-cuda-release/Release/plamatch_scale_benchmark.exe --compare-exe build/tmp/scale-optimization/baseline/plamatch_scale_benchmark.exe --output-dir build/tmp/my-scale-comparison --repeat 2
& ../../.venv/Scripts/python.exe -B benchmarks/analyze_scale_benchmarks.py --before build/tmp/my-scale-comparison/before --after build/tmp/my-scale-comparison/after --output build/tmp/my-scale-comparison/summary.json
```

每种算法、每个版本有两个进程块、四个热样本，每个提取样本取同轮两幅图耗时均值，再计算中位数及范围。
不要把重复块 CSV 与合并 CSV 同时计数；分析脚本自动忽略 `-block` 文件。
分析前要求尺寸、设备、特征上限、案例集合及全部输出校验码一致，缺少热样本会失败。
顺序运行全套旧版再运行全套新版容易受系统负载变化影响，最终结论应优先使用交错数据及其范围。

## 传输和显存追踪

另起一轮，使用 `--nsys` 指向本机 Nsight Systems 的程序。不要与普通耗时测量、编译或测试同时运行。
`--profile-only` 为每个案例单独捕获一次 run=0 的两个提取和一次匹配：

```powershell
& ../../.venv/Scripts/python.exe -B benchmarks/run_scale_benchmarks.py --exe build/windows-plamatrix-cuda-release/Release/plamatch_scale_benchmark.exe --output-dir build/tmp/my-scale-traces --profile-only --nsys nsys.exe --sample-memory --repeat 0
& ../../.venv/Scripts/python.exe -B benchmarks/analyze_scale_benchmarks.py --before build/tmp/my-scale-comparison/before --after build/tmp/my-scale-comparison/after --traces build/tmp/my-scale-traces --output build/tmp/my-scale-comparison/summary-with-traces.json
```

`--nsys` 接受文件路径，不通过 shell PATH 查找；上面的 nsys.exe 表示当前目录中的文件，实际使用时替换为安装路径。
追踪配置为 CUDA、关闭 CPU sampling/context switch sampling 和 CUDA event tracing、启用 CUDA memory usage、导出 SQLite。
分析输出包括：

- 全部记录到的 H2D/D2H/D2D 字节、次数及 GPU copy 活动耗时，包括算法内部传输。
- CUDA API 次数及主机时间、GPU kernel 分布，用于区分调度开销与内核热点。
- 按进程/设备重放 allocation/deallocation 事件得到的 **CUDA device/static 活跃分配峰值**。
  重复活跃地址、缺失配对或未知内存事件会报错，避免把损坏追踪当成结果。
- 追踪中的单个 CUDA pool 最大保留量、最大使用量。它们与活跃分配峰值分别报告，不能相加。

CUDA 分配峰值不包含所有显示驱动、上下文和库的未追踪物理显存。Pool 保留量也不是物理显存总峰值。
这些指标能比较本算法的分配压力；不能声称测出了整块显卡的总显存峰值。
指定 `--sample-memory` 后，另起独立的无 profiler 轮次，以请求间隔 100 ms 采样 GPU 0 的整卡显存，保存原始 CSV；要求 PATH 中存在 `nvidia-smi`。
分析中报告首个样本和采样最大值。当前 Nsight Systems 2025.5.2 在启用 CUDA event tracing 的大图轮次出现 0xC0000005，关闭该选项后一份中间探针成功，但最终新旧程序仍有相同异常；根因尚未定位，失败 SQLite 不纳入分析。可改用独立 `--sample-memory` 采样，并通过分析器的 `--memory-samples` 读取目录；该方式不提供内部活跃分配峰值。整卡数值包含显示/其他进程，而且采样可能漏过瞬时峰值；不冒充精确的本进程峰值。
API 时间、GPU kernel 时间和 copy 时间可能重叠，不能相加作为 pair_ms。Profiler 中的墙钟时间不用于普通延迟表。

## 长行直方图与 Gaussian 分块探针

```powershell
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode histogram --iterations 5 --require-cuda
.\build\windows-plamatrix-cuda-release\Release\plamatch_tensor_diagnostics.exe --mode gaussian-large --iterations 3 --require-cuda
```

直方图探针对照整行 scatter、连续 1024 项 scatter 和按 bin 展开后 ordered_sum，包含 36/128 bin、
625..80000 项长行、零值及有符号非精确浮点值，逐位对照独立的 Float32 标量左折叠真值。
这些对照是性能实验，不代表所有写法都会进入生产。
Gaussian 探针比较 0.5/1/2/4 Mi 个展开样本的预算，覆盖三种大图尺寸和两个 sigma，先核对结果再计时。

单独采样、使用已有交错对照汇总（不用 Nsight）：

```powershell
& ../../.venv/Scripts/python.exe -B benchmarks/run_scale_benchmarks.py --exe build/windows-plamatrix-cuda-release/Release/plamatch_scale_benchmark.exe --output-dir build/tmp/my-memory-run --sample-memory --repeat 0
& ../../.venv/Scripts/python.exe -B benchmarks/analyze_scale_benchmarks.py --before build/tmp/my-scale-comparison/before --after build/tmp/my-scale-comparison/after --memory-samples build/tmp/my-memory-run --output build/tmp/my-memory-run/summary.json
```

采样程序另起一次 run=0，不能将其耗时纳入普通延迟表；分析器核对对应案例的尺寸、设备、特征上限与校验码。
如果要汇总实图，采样命令也须加入交错对照相同的 `--real-pair`。

## CPU HCT 并发基准

配置 `-DPLAMATCH_BUILD_BENCHMARKS=ON` 后可构建 `plamatch_hct_concurrent`。这项测试只需 CPU 库。下面的例子以 8 张图为一批，用 4 个调用线程提取，并在最后一批结束后匹配 4 对相邻图像。

```powershell
& $exe --size 4096 --images 8 --workers 4 --repeat 3 --pairs
& $exe --input $first --input $second --workers 2 --repeat 3 --pairs
```

合成图从同一固定种子场景开始，后续图逐张右移 3、下移 2 像素。多次传入 `--input` 则使用指定的原尺寸影像，真实图像无平移真值时输出 `correct=NA`。每个调用线程按固定步长取图。输入生成、解码、创建调用线程、结果校验和匹配均在批次计时之外。运行 0 是冷批次，后续记录用于计算稳定吞吐量。每批都校验有序关键点和描述子，最后一批可附加匹配校验。

- `batch_ms` 是整批用时，`images_s` 为图像数除以整批秒数。`mean_call_ms` 与 `max_call_ms` 包含单次提取等待额度的时间。
- `base_mib` 在读入全部输入、建立调用线程后采样，`peak_mib` 为进程截至该批返回时的工作集峰值，`resident_mib` 是此时驻留量。内存读数包含所有输入和当前批次的输出。最终匹配在采样之后才开始。
- Windows 还记录进程私有提交量 `private_mib`、缺页计数增量 `faults` 和估算的其他系统负载 `background_pct`。缺页包含软缺页，不能直接换算成磁盘读取量。Linux 使用进程 RSS 和资源统计，未提供的内存计数显示 0，无法取得的负载显示 −1。

将同一份基准源码分别链接到优化前后的 Release 库。以下命令按旧、新、新、旧顺序交替运行，要求输出目录尚未创建。脚本核验全部进程和并发档位的输出，原始 CSV 与 `summary.csv` 写入同一目录。

```powershell
python -B benchmarks/compare_hct_concurrent.py --before $old --after $new --output $out `
    --sizes 512 1024 2048 4096 6144 8192 --workers 1 2 4 8 --images 8 --repeat 3 --rounds 3
```

Windows 可加 `--max-load 40 --max-wait 10`，每次启动前按 250 毫秒采样系统负载，低于或等于 40% 或等满 10 秒就启动。`launches.csv` 保存等待时间和启动前的负载，所有已启动的样本都参与统计。

单图内存对照可以改用 `--images 1 --workers 1 --no-pairs`。8 张 8192×8192 的浮点灰度输入本身占 2 GiB，建议先按机器可用内存选择尺寸和并发数。
