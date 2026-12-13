# 编解码源码来源与实现范围

PlaCV 的 CPU 与编解码实现没有第三方库依赖，也不编译 `3rdparty/opencv/`。可选 GPU 后端单独依赖 CUDA/PlaMatrix，与编解码源码无关；测试驱动单独使用 PlaTest，不传递到核心库。

PNG 的解析骨架、JPEG Huffman/DCT 实现、Deflate 解压和 TIFF LZW/PackBits 解压，适配自同一 PlaScan 工作区中已有的 PlaMatch 独立实现：

| PlaCV 文件 | 工作区来源 |
| --- | --- |
| `src/io/codecs/inflate.cpp` | `../plamatch/src/codecs/inflate.cpp` |
| `src/io/codecs/jpeg.h`、`jpeg.cpp`、`jpeg_entropy.cpp`、`jpeg_idct.cpp` | `../plamatch/src/codecs/` 同名文件 |
| `src/io/codecs/png.cpp` | `../plamatch/src/codecs/png.cpp` 的解析骨架 |
| `src/io/codecs/tiff_compression.cpp` | `../plamatch/src/codecs/tiff_compression.cpp` |

这是本地源码适配，不通过 PlaMatch 目标、头文件或二进制建立依赖；没有修改 PlaMatch。来源为适配时的工作区文件，未将其未提交内容描述为某个已发布版本。
PlaCV 层负责原始 UInt16/alpha PNG 输出、灰度 JPEG 输出、8/16/32 位 TIFF 整数预测恢复、类型化影像接入和独立的尺寸/输入/工作缓冲预算。
TIFF 文件目录、strip/tile 窗口读取和标量类型保存使用 PlaCV 自身实现，不沿用 PlaMatch 将样本归一化到浮点灰度的接口。

格式语义参考：

- [PGM 规范](https://netpbm.sourceforge.net/doc/pgm.html)、[PPM 规范](https://netpbm.sourceforge.net/doc/ppm.html)。
- [PFM 格式说明](https://www.pauldebevec.com/Research/HDR/PFM/)。
- [PNG 第三版规范](https://www.w3.org/TR/png-3/)。
- [JPEG T.81](https://www.itu.int/rec/T-REC-T.81/en)。
- [Microsoft BITMAPINFOHEADER](https://learn.microsoft.com/en-us/windows/win32/api/wingdi/ns-wingdi-bitmapinfoheader)。
- [OGC GeoTIFF 1.1](https://docs.ogc.org/is/19-008r4/19-008r4.html)：核心坐标标签、GeoKey引用和栅格语义；按原始值保存，不引入坐标重投影依赖。

GeoTIFF读写、窗口平移及元数据校验为PlaCV独立实现；RPC标签50844的92项字段顺序参照工作区 `../gdal/frmts/gtiff/geotiff.cpp` 的公开格式映射，没有复制GDAL实现或建立构建依赖。

源码未从 OpenCV 复制，也未移植或内嵌 libpng、libjpeg、libtiff、zlib、stb 等外部库。
`src/io/write_*.cpp` 为 PlaCV 独立编码实现：PNG 使用 stored Deflate 和自行计算的 CRC/Adler；TIFF/BigTIFF 写入无压缩标量条带；JPEG 使用分离 DCT、按质量生成的均匀量化值和自定义规范 Huffman 表，没有复制外部量化/熵编码常量表。
均值、中值、形态学、直方图、重采样与金字塔实现依据公开算法定义独立编写，没有从参考副本复制代码；二项式金字塔核为 `[1,4,6,4,1]`。
后续若引入新的参考或改编实现，应在此记录来源和适用许可。
