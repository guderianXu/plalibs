# 从照片重建并与 Metashape 比较

## 在 CUDA 上运行引导 HCT

使用同一版本的 PlaLibs 源码，配置照片目标时开启 `PLASFM_WITH_PHOTOS`、`PLAMATCH_WITH_PLAMATRIX` 和 `PLAMATRIX_WITH_CUDA`，将 `PLASFM_PLA_ROOT` 设为 PlaLibs 根目录，`PLASFM_PLAMATCH_SOURCE_DIR` 指向其中的 `plamatch`。若使用安装包，需重建并安装含 `hct_guided.h` 的 PlaMatrix 和启用该后端的 PlaMatch，再构建 PlaSFM。`PLASFM_TEST_REQUIRE_GPU=ON` 会在照片测试中加入六张照片的 CUDA 重建检查。

```powershell
plasfm_photos --matcher guided-hct --execution gpu --focal-px 700 --output result @photos
```

示例中的 `$photos` 是按顺序排列的照片路径数组，700 px 为下文六张样片的初值。默认 `--execution cpu`，`auto` 使用 PlaMatrix 默认设备。指定 `gpu` 时，缺少 CUDA 支持会报错。C++ 可将 `PhotoOptions::execution` 设为 `PhotoExecution::PlaMatrixGpu`。`PhotoResult` 的 `featureExecution`、`matchExecution`、`guidedExecution` 分别记录特征提取、种子或普通匹配和首次引导扩展使用的后端。所有像对都未进入扩展时，最后一项为空。

设备选择仅作用于特征与匹配阶段。种子使用 GPU 精确检索，可能与 CPU 有限预算搜索选出不同的匹配。CUDA 根据网格统计预测位置并生成同极性候选区间。CPU 保留按顺序累加种子、等距消歧、单应估计和双向去重。命令行的设备选项不会切换后续成轨和重建求解器。

### 多张影像和显存预算

引导匹配的 Tensor 路径按既定像对顺序分批运行，每批至多 16 对。用 `--guided-cache-mib 512` 或 `PhotoOptions::guidedCacheBytes` 调整种子与细节缓存的软预算。命令行单位为 MiB，C++ 单位为字节。默认 512 MiB。每图按种子上限 × 96 字节加细节上限 × 69 字节估算，包含网格编号及网格偏移的估计值。全场景可容纳时从一次 CUDA 提取中同时预装两层描述子和查询元数据。超出时按需载入，优先淘汰最近最少使用的影像。设为 0 时一次处理一个像对，完成后释放缓存。

预算只覆盖索引数据，至少要能容纳当前一个像对。金字塔、算子工作区、CUDA 上下文和分配器空闲块另占显存。大图的 CUDA 预装阶段会临时提高私有内存池的空闲页释放阈值，最多 2 GiB。提取后恢复阈值，下一次同步时可归还多余页。成轨前释放匹配缓存。可配合 `--pairs` 限制像对数量。成轨、匹配统计及回调沿用原始边顺序，回调取消在批结果交付时检查。

## 限制照片匹配的连接图

默认遍历全部无序像对。大数据可传入 `PhotoOptions::candidatePairs` 或 CLI 的 `--pairs FILE`。文件每行两个由空白分隔的影像 ID，按命令行照片顺序从 1 开始。允许空行和 `#` 注释。重复边和反向边合并，每个无序像对只匹配一次。显式空图、自环和越界 ID 会在提取前返回 `InvalidInput`。

```cpp
plasfm::PhotoOptions options;
auto& edges = options.candidatePairs.emplace();
for (plasfm::EntityId i = 1; i <= photos.size(); ++i)
    for (auto j = i + 1; j <= photos.size() && j <= i + 3; ++j)
        edges.push_back({i, j});
auto out = plasfm::runPhotos(photos, options);
```

60 张顺序拍摄的照片按上述窗口产生 174 条候选边，全配对为 1,770 条。窗口大小应根据实际重叠选择。连接图只限制特征匹配，成轨后仍可从多视图轨迹中选择共视影像做几何检验。检查 `out.pairs` 和 `out.reconstruction.quality.cameras` 以定位支持不足的影像。照片接口的 ID 从 1 开始，CLI 导出 TSV 中的影像索引沿用从 0 开始的格式。复用外部匹配时可直接调用[核心求解入口](external-matches.md)。

## 六张照片示例

默认实验只把六张 800 × 600 PNG 交给 PlaSFM。程序从像素提取特征、匹配并成轨，估计共享内参、畸变、六台相机的位姿和三维点。求解过程不读掩膜、标定表、外参、特征、轨迹、点云或 BA 成员名单。求解退出后，评测脚本才载入参考结果。

按原工程清单，这是一组视轴平行、纹理重复的合成影像，没有 EXIF 焦距或测量控制点。**同样不填标定时，双方都注册 6 台相机，847 个最终点全部对应。** 换用样例提供 700 px 初值的参考解，820 个共同点的三维 RMSE 达到 24.06。两种初始化会得到明显不同的深度。样例和各独立参考解的来源见[数据说明](../tests/data/six_photos/README.md)。

## 自动标定

可在 C++ 中直接调用 `plasfm::runPhotos(photos)`。命令行省略 `--focal-px` 或指定 `--focal-px auto`。初始主点位于图像中心，方形像素、零倾斜，畸变初值全为零。焦距初始化按以下步骤进行。

1. 在已成轨的共视观测中选择最多 32 个像对，每对至少 24 组不同的像素对应。用 PlaMatch 的 RANSAC 和局部优化拟合基础矩阵 F。按图像中心与对角线归一化，在对数焦距空间搜索，使 E = KᵀFK 的两个非零奇异值尽量相等。
2. 剔除最小值落在搜索边界、曲线过平、拟合残差过大，以及单应变换能够解释至少九成内点的像对。通过筛选的估计在对数域取中位数。多对参与时至少需要两对，且一致估计应占有效估计的多数。使用几何初值时记录 `FocalSource::Geometry`。
3. 仅有平移时，基础矩阵可呈反对称形式，改变焦距仍能得到合法的本质矩阵。六张样例图的 15 个像对均未提供稳定约束。程序会标记 `FocalSource::DiagonalPrior` 并发出 `photos_focal_prior` 警告。按 36 × 24 mm 画幅、等效 50 mm 的通用视角和图像对角线计算起点，本组为 1155.6254 px。焦距在注册和 BA 中继续优化。此约定无须知道实际传感器尺寸。
4. 设置 `PhotoOptions::requireGeometricFocal = true` 或加 `--require-geometric-focal` 时，约束不足会在注册前以 `photos_focal_unobservable` 退出。需要使用外部初值时，在 C++ 中给 `focalLengthPixels` 赋正值，或传 `--focal-px F`。已知焦距路径在初始像对上使用正深度点和按观测尺度加权的调整。

`PhotoResult::calibration` 保留初值和判定依据，`PhotoResult::input` 包含独立生成的测量及初始相机。最终参数以 `reconstruction.cameras` 中发布的模型为准。

## 开启照片入口

核心目标 `plasfm::plasfm` 保持原有的四项依赖。可选目标 `plasfm::photos` 需要包含 `include/plamatch/guided_hct.h` 的 PlaMatch。可通过 `PLASFM_PLAMATCH_SOURCE_DIR` 指定源码，或通过 `CMAKE_PREFIX_PATH` 使用已安装的 PlaMatch 包。

以下命令从 PlaSFM 根目录执行。在 Windows 上使用带有 MSVC、CMake 和 Ninja 的开发者 PowerShell。四个基础库的版本见 [cpu-stack.lock](../cpu-stack.lock)。已安装这些库时，去掉 `PLASFM_PLA_ROOT` 并设置 `CMAKE_PREFIX_PATH`。构建环境还需要 OpenMP 和 tinyxml2，依赖库的测试需要 Google Test。

```powershell
$plaRoot = (Resolve-Path ..).Path
cmake -S . -B build/photos -G Ninja -DCMAKE_BUILD_TYPE=Release `
  "-DPLASFM_PLA_ROOT=$plaRoot" "-DPLASFM_PLAMATCH_SOURCE_DIR=$plaRoot/plamatch" `
  -DPLASFM_WITH_PHOTOS=ON -DPLASFM_BUILD_TESTS=ON -DPLASFM_INSTALL=ON `
  -DPLAMATRIX_WITH_CUDA=OFF -DPLAMATRIX_WITH_OPENCL=OFF -DPLAMATRIX_WITH_VULKAN=OFF
cmake --build build/photos --parallel 4
ctest --test-dir build/photos -R 'plasfm_(photo|self_calibration)' --output-on-failure
```

如需全新拉取基础库，可用 [CPU 构建说明](../README.md#reproduce-the-cpu-stack) 安装指定版本，再按上述步骤配置照片入口。仅当配置时找到 Python 3 和 NumPy，CTest 才注册独立的 Sim(3) 比较和评测器自检。C++ 图像解码、求解与导出均不使用 Python。

## 默认实验与对照

传入照片的顺序决定图像编号。掩膜按对应图像的完整文件名查找。命令行默认采用引导 HCT，`--adaptive` 保留最终 BA 的自适应标定。各实验输出互相独立。只跑自动标定时，执行下方的第一条求解命令即可。

```powershell
$images = (Get-ChildItem tests/data/six_photos/images/*.png | Sort-Object Name).FullName
$cli = "./build/photos/plasfm_photos.exe"
& $cli --output results/auto @images
& $cli --focal-px 700 --output results/bare @images
& $cli --focal-px 700 --masks tests/data/six_photos/masks --adaptive --output results/masked @images
& $cli --matcher hct --focal-px 700 --output results/hct @images

python -B scripts/compare-photos.py results/auto --mode auto --check
python -B scripts/compare-photos.py results/auto --mode bare --output results/auto/vs-bare
python -B scripts/compare-photos.py results/bare --mode bare --check
python -B scripts/compare-photos.py results/masked --mode masked --check
python -B scripts/compare-photos.py results/hct --mode bare
python -B scripts/report-photos.py results --output results/index.html
```

PowerShell 可用 `./scripts/run-six-photos.ps1 -Executable ./build/photos/plasfm_photos.exe -OutputDirectory ./results -Compare` 跑自动标定、两种对齐评测和离线报告。省去 `-Compare` 只求解。加 `-Mode all` 运行全部四组实验，追加 `-Sensitivity` 运行焦距对照。

普通 HCT 的对照参考仍为无掩膜引导匹配解。由于点集不同，普通 HCT 仅报告对齐统计，不使用引导匹配的 `--check` 回归阈值。可选的焦距对照从相同照片重跑 600、800 和 960 px 初值，输出到 `results/focal600` 等目录。运行日志保存为 `results/focal960.log` 等同名文件时，报告可标出初始像对和 BA 重试。报告支持 `--linux path/to/linux-results` 切换另一组结果。

报告的像对视图展示两图共享的完整轨迹及其去留。直接匹配数统计该像对通过局部过滤的边。两图间可能通过其他影像间接连通，也可能在成轨时剔除冲突观测，因此这两个计数不必相等。

Linux 使用相同的命令行参数。安装 bubblewrap 后可用以下命令做一次文件和网络隔离。脚本要求目标目录为空，仅向求解进程挂载本机构建的 CLI、动态运行库、六张图和输出目录。评测在退出隔离环境后运行。

```sh
bash scripts/run-photos-isolated.sh build/photos/plasfm_photos results/isolated
python3 -B scripts/compare-photos.py results/isolated --mode auto --check
```

## 数据流和限制

1. 用 PlaMatch 解码为 RGB8，再转换成量化亮度。HCT 在同一金字塔上分别按尺度和响应挑选种子与细节特征。该样例每图有 2,000 个种子描述子和 3,840 个细节描述子。
2. 引导模式用 `matchHct` 匹配种子，局部一致性检验通过至少 10 对后，用种子网格预测双向搜索位置。没有邻域支持时尝试单应变换。在同极性的局部网格内用 MLDB 汉明距离和 0.8 比值检验匹配细节方向行，合并双向匹配，做局部一致性过滤。普通 HCT 直接对单层特征调用 `extractHct` 和 `matchHct`，相同检测点的方向会归并。
3. 以图像编号和特征行号为节点，按匹配边构建连通分量。同一分量中某一相机出现多个候选时，去掉该相机在此分量中的全部冲突观测，其余相机仍可成轨。过滤长度不足、近静止轨迹，再按每图空间配额和可选掩膜筛选。掩膜黑色像素剔除整条轨迹，默认还做邻域扩展。
4. 将测量值从 PlaMatch 的像素中心坐标加 0.5 转为图像左上角原点坐标。初始化焦距后，用五点 RANSAC、正深度、视差和第三图试注册选择初始像对。自动标定路径在相对姿态精化时使用有符号逆深度，重新检查双向极线误差与视差。实际建点仍要求正深度。自动标定选出 02 和 04，随后用 P3P 注册 00、05，最后加入 03 和 01。增量 BA 从第一轮开始优化焦距和一阶径向畸变。显式给定 700 px 的两组引导实验均选出 01 和 03。
5. 局部 BA 和结构筛选后，使用全部候选观测重新三角化，独立决定首轮组装成员。默认最终 BA 同时优化共享焦距、主点、三项径向和两项切向畸变。如果放开内参后求解失败，按最后一次通过验证的自适应模型从组装初值重试，并记录 `track_calibration_retry`。两次求解使用相同质量门限。主实验和带掩膜实验均未触发重试。

照片入口目前支持同尺寸、同标定、全局快门透视帧，采用 CPU，未给连接图时遍历全部像对。像对数量随影像数平方增长。自动初始化只用图像测量和尺寸，无需 EXIF。可通过 `--downscale` 指定 0、1、2、4、8，0 为上采样。默认 `--keypoints-per-mpx 8000 --tiepoint-limit 4000`。后者为跨图共享轨迹的空间选择配额，设 0 关闭。引导检索要求同极性邻域至少有 256 个候选，低纹理或低配额可改用普通 HCT。

C++ 调用见 [photos.hpp](../include/plasfm/photos.hpp)。输入顺序对应库内从 1 开始的 ID。查看 `PhotoResult::input` 可审计独立构建的轨迹，查看 `reconstruction.status` 确认重建状态。命令行返回 0 表示完整成功。部分成功也可导出已有几何，但返回非零。重复运行会覆盖目标目录中的同名表格。

## 弱连接、焦距可信度与诊断

默认仍求解主模型。需要在注册停滞时处理剩余视图可使用 `--recover-components`，C++ 对应 `options.solver.recoverComponents = true`。每次只用未注册影像的轨迹建立局部模型。合并优先用至少四对独立的三维点做 Sim(3) 验证。共同三维点不足时，可用两侧各自有深度的不同地标做双向后方交会，再用独立的双视图匹配验证。两条路径均须通过联合 BA 与平差后的复查。弱连接图可能所有照片都有局部位姿，同时仍有多个独立坐标系。请同时检查 `status`、`components` 和 `registered`。

```sh
plasfm_photos --output model --recover-components --focal-px 3310.4 --downscale 0 --keypoints-per-mpx 40000 IMAGE...
```

以 Middlebury Dino Sparse Ring 按拍摄顺序输入 16 张照片为例。下表为 Windows x64、MSVC 19.44、Release、CPU、引导 HCT 的复测。高密度行都用上述 3310.4 px 起点与采样设置，默认遍历 120 对。参考外参只在求解结束后用于评估。中心误差为 Sim(3) 对齐后的相机中心 RMSE 除以参考相机中心的最大两两距离。只在单模型覆盖全部照片时列出该误差。

| 输入及选项 | 已注册 / 模型数 | 三维点 | 观测 RMS / px | 中心相对 RMSE | 旋转误差中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 默认，无焦距 | 7 / 1 | 237 | 1.329 | — | — |
| 无焦距、启用恢复 | 16 / 4 | 433 | 1.387 | — | — |
| 高密度、关闭恢复 | 7 / 1 | 769 | 0.580 | — | — |
| 高密度、启用恢复 | 16 / 1 | 1,572 | 0.613 | 0.631% | 0.912° |
| 高密度、启用恢复、固定内参 | 16 / 1 | 1,557 | 0.604 | 0.618% | 0.957° |
| 高密度、启用恢复、环上前后各两张邻图 | 16 / 1 | 1,592 | 0.615 | 0.566% | 0.842° |

最后一行用 `--pairs` 只列出环上距离不超过 2 的 32 对图像，首尾相连。该连接图依赖已知的环拍顺序。默认采样且不提供焦距，启用恢复后四个独立模型分别有 7、5、2、2 张照片，仍返回 `PartialSuccess`。保持高密度全匹配但去掉焦距初值时，32 个候选像对都未提供有效的焦距证据，回退后只恢复 14 张、两个局部模型。使用 `--require-geometric-focal` 会在回退前报告 `photos_focal_unobservable`。跨区几何不足时，先看 `attempt_failures.tsv` 和 `component_merges.tsv`，优先补充两侧均有多个视角的匹配。

上述高密度全匹配先独立注册 7 张和 9 张。跨区 121 条轨迹中，只有 1 条在两侧都有可靠深度。影像 13、6 分别有 8/11、3/7 条跨区深度关联通过检验。联合 BA 后，另有 24/28 和 16/27 条留出匹配通过，两组验证都不参与变换拟合和 BA。该解的焦距为 3314.49 px，K2、K3 达到边界，标定仍标为低可信度。

### 理解焦距证据

- `PhotoResult::calibration` 给出初始焦距来源和几何检验的像对数。`reconstruction.calibrationGroups` 按分量、标定组报告最终焦距、相对漂移、内参掩码、畸变是否参与优化和弱几何原因。低重投影误差不能独立验证标定或尺度。
- `confidence` 为启发式风险提示。影像不足 4 张、组内中位视差小于 1°、相对首相机的最大光轴变化小于 2°、分量点数不足 10 或点云最小与最大主轴标准差之比小于 0.01 都会提示弱几何。焦距变化超过 20%、释放的畸变参数触及优化边界、仅部分注册、分量独立、未过质量门限及采用对角线先验也会降低可信度。短基线和近纯旋转会使深度难以确定。近平面场景对标定的约束也可能不足。
- `observability` 区分 `not_tested`、`weak`、`supported`。给定初值本身不提供可观测性证据。自动几何估计至少有两对达成共识，且最终几何没有弱信号，才可能得到 `supported`。有弱信号时检查 `reasons`。独立实测标定可用 `--focal-px F --fixed-intrinsics` 锁定，也可只提供起点。对角线回退不可接受时用 `--require-geometric-focal`，失败诊断为 `photos_focal_unobservable`。
- `--max-focal-drift 0.2` 限制相对初值的绝对变化为 20%，默认不限制。超限返回 `QualityRejected`，保留诊断，无新几何导出。漂移是相对起点的变化，跟参考标定误差是两个量。Ignatius 前三张照片的对角线先验从 2545.74 px 变为 1385.15 px，变化 −45.59%，比参考 1164.59 px 高 18.94%。指定初值 1344 px 时得到 1124.07 px，RMS 从 1.506 降至 0.306 px，仍有 `few_views` 警告。

### 影像编号与输出文件

`--pairs` 与 `track_pair_selected` 采用从 **1** 开始的影像 ID。日志同时给出 `seed_image_ids_1based`、`seed_image_indices_0based` 和 `seed_filenames`。例如 ID 2、16 对应数组下标 1、15。旧的 `source_seed_images` 沿用下标。下列新增诊断在有求解记录时写到输出根目录。

| 文件 | 用途 |
| --- | --- |
| `components.tsv` | 分量、已注册影像的 1 基 ID 和文件名 |
| `registration.tsv` | 最后仍未注册的影像、具体阶段、独立关联、内点、初始像对另一端及建议补匹配的邻居 |
| `attempt_failures.tsv` | 每次尝试的失败详情，包括后来在其他局部模型注册的视图 |
| `component_merges.tsv` | 逐次合并的跨区轨迹、独立深度、交会视图 ID 与文件名、两个方向的关联和内点、两侧留出检验、是否接受及原因 |
| `calibration_groups.tsv` | 按分量、标定组输出焦距、完整参数、可信度、风险原因和触及边界的 `limit_mask` |
| `attempts.tsv` | 按尝试和阶段统计次数、输入规模、迭代数、耗时、初始像对和文件名。相同尝试的 `elapsed_s` 只计一次 |

标定表中的 `mask` 和 `limit_mask` 分别对应 C++ 的 `effectiveIntrinsicMask` 和 `atLimitMask`，从左到右按 PlaBundle 的枚举顺序。后者只标出已释放且触及边界的畸变项。切向项 `p1_metashape`、`p2_metashape` 与 `FrameCalibration` 顺序一致。旧 `cameras.tsv` 保留原 Brown–Conrady 顺序，照片入口中两项顺序相反。

详情见[外部匹配指南](external-matches.md)。未合并的几何表按 `component_ID/` 分目录保存，每个分量有独立的 `assembled.tsv`、`cameras.tsv`、`points.tsv` 和 `projections.tsv`。前端四张表共用一份。不能把不同目录中的三维点直接拼到一起。用不同输出目录保存各次运行，避免沿用上一轮的文件。

## 对齐和评估

原有八个 TSV 表的图像、轨迹和观测编号均从 0 开始。

| 文件 | 数据 |
| --- | --- |
| `calibration.tsv` | 初始焦距、来源、测试及达成一致的像对数 |
| `features.tsv`、`pairs.tsv` | 每幅图的特征数和每对图的种子、候选、保留数 |
| `observations.tsv` | 所有前端轨迹的观测编号、像素坐标和特征尺度 |
| `assembled.tsv` | 最终 BA 前重新三角化选入的轨迹 |
| `cameras.tsv` | 相机中心、行主序相机到世界旋转、尺寸和最终共享内参 |
| `points.tsv`、`projections.tsv` | 最终三维点、投影坐标和逐观测像素残差 |

`compare-photos.py` 只处理求解完成后的导出。使用六个相机中心做 SVD，估计正尺度和正确旋转的相似变换，拒绝完全共线的相机配置。将同一变换应用到所有中心、相机到世界的旋转和三维点。另以五个中心拟合，轮流验证留出的一个中心。留一结果只用于诊断。脚本按 Brown 模型独立重算每条投影，并检查相机正深度、观测归属和完整性。

三维点按完整观测组对应。每个观测组包括图像编号和原始二进制单精度的 x、y、尺度，按视图顺序计算 SHA-256。完全相同的多方向观测按原始轨迹中的出现次序区分，另报两侧都只有一个副本的子集。求解轨迹编号和最近三维点均不参与对应。对照数据包括参考相机和最终点几何、摘要与重数，自动标定参考还保存了最终 Brown 参数，详见[来源说明](../tests/data/six_photos/README.md)。

评测结果保存在每个导出目录下的 `comparison/`。可直接打开 `aligned.ply` 查看变换后的全部重建点，`track` 属性指向轨迹编号。对应关系和误差保存在 `points.csv`、`cameras.csv` 和 `measurements.csv`。自动标定实验另有 `calibration.csv`，列出八个参数及差值。相似变换见 `sim3.json`，汇总见 `summary.json` 及 `summary.csv`。同一自动标定解与旧参考的交叉对比写入 `auto/vs-bare/`。报告可切换参考解。勾选“仅相机”可单独查看中心与光轴，重叠的位置可重复点选。

## 六图结果

下表为 Windows x64、MSVC 19.44、Release、CPU 运行结果。三组引导实验均将 11,000 对候选筛成 6,220 对。无掩膜组保留 1,794 条轨迹和 4,334 次观测。掩膜筛掉 1,197 条轨迹，剩余 597 条和 1,343 次观测。三组的完整观测摘要和顺序均与各自参考一致。

| 配置 | 相机 | 轨迹 | 组装 | 最终点 | 对应点 / 参考点 | 有效投影 | 重投影 RMS (px) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 引导 HCT，自动标定 | 6/6 | 1,794 | 995 | 847 | 847/847 | 1,758 | 0.105429 |
| 引导 HCT，700 px 初值 | 6/6 | 1,794 | 1,051 | 877 | 877/877 | 1,858 | 0.091698 |
| 引导 HCT，700 px、掩膜、自适应标定 | 6/6 | 597 | 442 | 417 | 417/417 | 894 | 0.488213 |
| 普通 HCT，700 px 初值 | 6/6 | 1,072 | 675 | 517 | 322/877 | 1,140 | 0.249140 |

| 配置 | 中心 RMSE | 留一中心 RMSE | 旋转 RMSE (°) | 三维点 RMSE | 双侧唯一的点数及 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 引导 HCT，自动标定 | 4.22e−8 | 6.21e−8 | 2.23e−4 | 1.88e−4 | 529 / 1.92e−4 |
| 引导 HCT，700 px 初值 | 1.36e−8 | 2.70e−8 | 3.29e−5 | 2.92e−5 | 531 / 2.95e−5 |
| 引导 HCT、掩膜、自适应标定 | 4.32e−9 | 1.21e−8 | 9.87e−8 | 2.91e−6 | 235 / 3.10e−6 |
| 普通 HCT | 0.174692 | 0.246251 | 6.5311 | 4.4411 | 222 / 4.4263 |

自动标定组使用 Metashape Pro 2.3.2 build 22956 从六张原图另跑的参考解，未设置 `user_calib`。在同一批 1,758 条观测上，PlaSFM 和参考解的重投影 RMS 分别为 0.10542913 和 0.10542843 px。下表中主点自图像左上角起算。Metashape 的中心偏移已加上半宽、半高，切向畸变系数已转换为 PlaCamera 的 Brown–Conrady 顺序。

| 参数 | PlaSFM | Metashape |
| --- | ---: | ---: |
| 焦距 / px | 2271.727815 | 2271.725784 |
| 主点 x / px | 614.430046 | 614.425519 |
| 主点 y / px | 112.679217 | 112.679821 |
| k1 | −0.00617200 | −0.00617227 |
| k2 | −0.02509601 | −0.02509175 |
| k3 | 0.14664658 | 0.14662327 |
| p1 | 0.00068954 | 0.00068954 |
| p2 | 0.01599938 | 0.01599896 |

Linux GCC 的三组引导模式分别对应 847、877 和 417 个点，三维 RMSE 为 1.10e−4、1.50e−4 和 5.77e−6。自动标定解的参考中心接近共线，中心化后的第二与第一奇异值之比约为 0.00113。绕基线的全局旋转对微小数值差异较敏感。Windows 上 15 对相机的相对旋转 RMSE 为 1.39e−7°。

**对照说明。** 仅切换到给定 700 px 初值的 Metashape 参考，重新估计 Sim(3)，相机中心 RMSE 为 0.30332，旋转 RMSE 为 3.43279°，820 个共同点的三维 RMSE 为 24.05682。Metashape 的两次不同初始化之间也有近似的差异。自动标定中 00 与 01、03 与 04 的估计相机中心分别非常接近。这些数值衡量解之间的一致性，所有距离均为相应参考坐标系的局部单位。没有实测真值，无法据此推断绝对尺度或镜头的真实标定。

## 有真值的补充检验

运行 `python -B tests/photo_calibration_test.py ./build/photos/plasfm_photos.exe`。脚本生成有转角、遮挡和不同深度的六图场景，每组只将六张临时 PGM 的路径交给命令行，并启用 `--require-geometric-focal`。真值只用于生成和评估。畸变误差按覆盖画幅的 17 × 13 个网格位置计算，对比两套 Brown 模型产生的像素位移向量。高阶系数有相关性，单看系数差可能高估或低估整幅图的变形。

| 真值焦距 / px | 几何初始值 / px | BA 焦距 / px | 主点误差 / px | 畸变位移 RMS / px |
| ---: | ---: | ---: | ---: | ---: |
| 424 | 450.205 | 425.132 | 0.399 | 0.100 |
| 572 | 598.060 | 572.361 | 0.854 | 0.131 |
| 927 | 916.605 | 927.704 | 0.793 | 0.057 |

三组均注册六台相机。这里的误差只适用于这三组合成测试，不能作为其他镜头的精度保证。
