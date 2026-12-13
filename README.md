# PlaLibs

用于行星影像处理、摄影测量和三维重建的 C/C++ 库。九个项目的源码都在本仓库中，克隆后可直接进入对应目录，按各项目的 README 配置、构建和测试。

| 项目 | 主要功能 |
| --- | --- |
| [PlaCV](placv/README.md) | 影像读写、GeoTIFF 元数据、窗口读取和基础处理 |
| [PlaMatch](plamatch/README.md) | HCT、SIFT 和 RootSIFT 特征提取与匹配 |
| [PlaCamera](placamera/README.md) | 相机模型、投影与参数处理 |
| [PlaCoordinate](placoordinate/README.md) | 坐标系统和坐标转换 |
| [PlaSFM](plasfm/README.md) | 从影像匹配和观测数据重建稀疏三维结构 |
| [PlaBundle](plabundle/README.md) | 光束法平差和控制网平差 |
| [PlaPoint](plapoint/README.md) | 点云处理及 GPU 加速 |
| [PlaMatrix](plamatrix/README.md) | 矩阵运算和稀疏优化 |
| [PlaTest](platest/README.md) | C 和 C++ 测试框架 |

各项目保留独立的 CMake 构建入口。需要其他 PlaLibs 组件时，请从上表对应目录构建依赖，并按项目说明配置安装路径。
