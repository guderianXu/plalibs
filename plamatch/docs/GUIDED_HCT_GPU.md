# Guided HCT 的 CUDA 执行与验证

## 使用

默认仍为 CPU。命令行传入 `--execution gpu` 要求 CUDA，缺少后端或设备时会报错。`--execution auto` 选择 PlaMatrix 默认设备，引导算子支持 CPU 和 CUDA。C++ 调用需要同时设置 `GuidedHctOptions::execution` 和 `MatchOptions::execution.execution`，参见 [README](../README.md#引导-hct)。

```powershell
plamatch_cli guided-hct left.jpg right.jpg matches.csv --execution gpu --details
plasfm_photos --matcher guided-hct --execution gpu --output model @photos
```

PlaMatch 的 CSV 是扩展匹配。两端行号索引各自的 `detail`。PlaSFM 示例的 `$photos` 是有序路径数组。两条命令都会报告实际后端，若没有足够的种子匹配则跳过扩展。几何验证和 SfM 求解不受此选项控制。

## 构建

下面在 PlaLibs 根目录运行，使用已配置的 MSVC、Ninja、CUDA 和 CMake。示例中的架构 120 对应本次测试的 RTX 5080，其他显卡按实际架构设置。测试还需要 PlaMatch 的 Python 测试依赖。若使用安装包，需要先安装提供 `plamatrix/tensor/ops/hct_guided.h` 的新版 PlaMatrix，再重新构建 PlaMatch 和所有使用它的应用。

```powershell
$root = (Get-Location).Path
$work = Join-Path $root 'tmp/guided-hct-check'
New-Item -ItemType Directory -Force -Path $work | Out-Null
$env:TEMP = $env:TMP = $env:TMPDIR = $work
$env:CUDA_CACHE_PATH = Join-Path $work 'cuda-cache'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location $work
cmake -G Ninja -S "$root/plamatch" -B build -DCMAKE_BUILD_TYPE=Release `
  -DPLAMATCH_WITH_PLAMATRIX=ON "-DPLAMATCH_PLAMATRIX_SOURCE_DIR=$root/plamatrix" `
  -DPLAMATRIX_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 `
  -DPLAMATRIX_WITH_OPENCL=OFF -DPLAMATRIX_WITH_VULKAN=OFF `
  -DPLAMATCH_BUILD_TESTS=ON -DPLAMATCH_TEST_REQUIRE_GPU=ON
cmake --build build --target plamatch_cli plamatch_guided_tests
ctest --test-dir build -R GuidedHct --output-on-failure
```

## 哪些步骤在 GPU 上运行

- 提取共享高斯金字塔。在 LoG 检测、定位后和分配方向后各做一次混合配额筛选。每格先按响应选点，再按尺度从剩余点中补足。保留的方向行只计算一次 MLDB。CPU 沿用原有位置排序规则拆成种子和细节两层。
- 种子按极性做精确双向汉明 Top-2。GPU 模式跳过 CPU 森林构建。种子索引可复用设备缓存。CPU 使用有限搜索预算，候选较多时两者可能选出不同的种子。
- 至少有 10 对种子通过筛选时，CUDA 预测目标位置并生成候选区间。CPU 聚合种子、裁决等距邻格，必要时拟合单应矩阵。按极性和网格行排列目标描述子，每个 3×3 窗口最多形成三个连续区间。CUDA 提取默认从同一份 MLDB 预装种子和细节缓存，供两个方向和多个像对复用。参见[预装与设备网格实测](GUIDED_HCT_SPATIAL.md)。细节输入改变后会重建缓存。
- CUDA 每个 warp 处理一条查询，至少 256 个同极性候选才执行搜索。严格使用 `best < ratio * second`，并列最近邻无法通过。支持取消的任务每批最多 32,768 条查询，设备网格在无需取消时可合并至 262,144 条。双向合计不超过当前上限时共用一次上传、一次算子提交和一次下载。CPU 将两个方向的结果稳定去重，GPU 执行可选的局部一致性筛选。

## 首版单像对实测

以下为引入显存常驻前的单像对数据。当前版本另有[批量匹配和显存对照](GUIDED_HCT_BATCH.md)。

Windows x64，MSVC 19.44 Release，Ryzen 9 9950X3D，GeForce RTX 5080，CUDA 13.1，驱动 610.88。每个像对在同一进程中只解码一次，CPU 和 GPU 交替先后运行。每轮重建两个索引，计时含两图顺序提取和首次匹配的数据传输，不含解码、写文件和外部几何验证。每种后端先预热一次。耗时单位为毫秒，各列分别取中位数，总耗时按每轮直接测量。测试期间有背景负载，不能将单次机器上的加速比当作性能保证。

### 已知平移

两张 JPEG 的已知位移为右移 3 px、下移 2 px。每张图上限为 2,000 个种子和 4,000 个细节方向行。以下为首轮各 5 次的中位数，箭头为 CPU 到 GPU。六组最终匹配坐标逐行一致。通过率为匹配位移与已知位移的欧氏距离不超过 2 px 的比例。

| 边长 | 双图提取 | 首次匹配 | 合计 | 合计加速 | 细节行 A / B | 匹配对 | 通过率 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 7.7 → 5.9 | 8.8 → 3.6 | 16.0 → 9.5 | 1.69× | 3226 / 3249 | 2904 | 99.86% |
| 1024 | 21.5 → 11.8 | 9.7 → 4.5 | 30.9 → 15.9 | 1.94× | 4000 / 4000 | 3134 | 99.71% |
| 2048 | 60.4 → 22.3 | 9.0 → 4.6 | 69.2 → 26.4 | 2.62× | 4000 / 4000 | 3167 | 99.91% |
| 4096 | 275.6 → 67.7 | 10.1 → 7.1 | 287.5 → 76.7 | 3.75× | 4000 / 4000 | 3216 | 99.72% |
| 6144 | 691.9 → 162.4 | 10.3 → 11.1 | 706.8 → 173.1 | 4.08× | 4000 / 4000 | 3218 | 99.13% |
| 8192 | 1270.8 → 238.1 | 9.4 → 20.7 | 1283.7 → 258.8 | 4.96× | 4000 / 4000 | 3205 | 98.85% |

大图低配额的收益主要来自提取，单独匹配有时更慢。第二轮平移测试与多任务编译重叠，512 图的 CPU 合计中位数升至 795 ms，未用于上表。匹配数量和坐标复核结果不变。

### 6000×4000 航片

使用同一航带的 002–009 号影像，两两相邻分为四对。依据附带的 Tsai 相机参数去畸变并计算双向极线距离，以两端较大值不超过 2 px 为通过。该指标反映几何一致性，沿极线的错配也可能通过。

- 默认配额下，四对分别保留 716、845、963、905 对匹配，两端坐标与顺序均一致。3,296 / 3,429 对通过极线检查，均为 96.12%。每对先做 5 次测量，再取四对中位数。两轮双图提取加匹配分别为 410.1 → 216.8 ms 和 387.6 → 112.7 ms，单独匹配分别为 17.2 → 37.5 ms 和 17.4 → 15.4 ms。
- 第一对按每百万像素 8,000 个细节点配置，种子和细节上限分别为 19,200 和 192,000。实际细节行 138,786 / 137,314，种子匹配 5,069 → 5,067。扩展匹配均为 37,129 对，其中 37,104 对两端坐标完全相同。通过率 94.217% → 94.223%。首轮 3 次、复测 5 次的总耗时分别为 846.8 → 283.4 ms 和 1047.1 → 369.6 ms。单独匹配分别为 236.7 → 128.1 ms 和 282.3 → 145.6 ms。

### 六张照片重建

PlaSFM 六张样片，700 px 焦距初值、15 个像对。两端均注册 6/6 台相机。CPU 与 GPU 分别保留 6,220 与 6,200 对匹配，形成 1,794 与 1,808 条轨迹，重建 877 与 889 个三维点。重投影 RMS 分别为 0.091698 和 0.091844 px。两个解使用的观测集合不同，不能由点数推断三维精度。
