# 第三方参考源码

## OpenCV

`opencv/` 保存供 PlaCV 实现参考的官方源码，当前未接入 PlaCV 的构建或链接依赖。

- 官方仓库：https://github.com/opencv/opencv.git
- 拉取日期：2026-10-30
- 分支：`5.x`
- 版本标识：`5.1.0-pre`（开发版本）
- 提交：`2f5613fd94c131c6a52228c6293aabb2eef2d383`
- 拉取方式：单分支、深度为 1 的浅克隆；包含该提交的源码文件，不包含完整历史。
- 管理方式：独立的本地 Git 克隆，由本目录 `.gitignore` 排除，未注册为上层仓库的子模块。

常用参考入口：

| 路径 | 内容 |
| --- | --- |
| `opencv/modules/core/include/opencv2/core/` | 数据容器和核心公开接口 |
| `opencv/modules/core/src/` | 内存、数组运算、类型转换和执行实现 |
| `opencv/modules/imgcodecs/src/` | 影像读写及编解码适配 |
| `opencv/modules/imgproc/src/` | 滤波、梯度、重采样、几何变换等实现 |
| `opencv/modules/imgproc/test/` | 图像处理正确性测试 |
| `opencv/modules/imgproc/perf/` | 图像处理性能测试 |
| `opencv/LICENSE` | 上游许可证 |

参考源码按记录的提交使用，更新前检查本地改动，更新后同步记录提交号和版本标识。
引用或改编具体实现时，在正式代码或文档中记录来源文件与提交，并保留适用的许可和版权声明。
实验程序、对比构建及输出仍遵循项目 `AGENTS.md`，放在 `D:/tmp/placv/` 下。
