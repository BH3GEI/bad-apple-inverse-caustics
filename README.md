# Bad Apple!! · 透明自由曲面焦散

每帧使用均匀的平行白光照射一块 80 × 80 mm 的透明板。光线垂直入射平底，经过折射率为 1.500 的介质，从单值自由曲面射入空气。接收平面到曲面最低点的轴向距离为 600 mm。材料模型采用无吸收、理想增透界面，忽略色散、衍射和表面粗糙度。

## 逆向求解与成像

剪影仅进入曲面设计。320 × 320 网格中，中央 320 × 240 区域给出成像目标，上下两条接收带容纳多余光通量。目标暗部的照度为入射照度的 8%。剪影占比变化时，全域积分保持一致。

设计程序在镜像延拓的网格上，用 FFT 迭代求解逆向 Monge–Ampère 方程 det(I + Hess u) = ρ。逐点反演传输映射，由折射矢量求所需表面斜率，再通过 Poisson 积分恢复高度。该设计包含有限网格和积分近似，最终画面来自对恢复曲面的独立正向追踪。

每帧发射 3840 × 3840 条等权光线。CUDA 核对 Catmull–Rom 曲面计算高度和解析导数，用矢量 Snell 定律求出射方向，与接收面相交后将光通量线性分配到邻近像素。完整接收网格为 960 × 960，片中显示中央 960 × 720 区域。HUD 中的误差为完整接收网格上的光通量总和相对于入射量的绝对相对误差。墙面采用固定显示曲线。左图用颜色显示表面法线，PV 表示设计高度的峰谷差。

## 运行

在有 NVIDIA GPU、CUDA、CuPy、NumPy、OpenCV、Pillow 和 FFmpeg 的 Linux 环境运行。输入剪影文件按 s_0000.png 至 s_6569.png 编号。视频输出为 H.264、1920 × 1080、30 fps。样片可替换下列命令中的起始帧、帧数及音轨起点。

```sh
# 仓库内的 full.bits 包含完整的 6570 帧设计输入。
# 如从 s_0000.png 等源文件重新打包，运行以下命令。
# python pack.py data/silfull 0 6570 raw.bits
# python clean_masks.py raw.bits full.bits
python render.py full.bits 0 output
ffmpeg -i output/video.mp4 -i data/audio.m4a -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -af apad -t 219 -movflags +faststart master.mp4
python lens.py output/h-300.npy caustic-lens-frame-300.stl
```

## 实体透镜

STL 按毫米解释。平底朝向平行光源，曲面朝向接收屏，平底至接收屏 602 mm。打印时采用透明材料并以实际固化折射率校核工作距离。层纹、散射、抛光导致的面形变化及光源发散角均会影响实物图像。几何文件可通过软件验证，实物效果需打印后测量。

## 文件与素材

full.bits 按时间、行、列顺序保存 6570 张 320 × 240 单色目标图，每 8 像素高位在前打包，再用 zlib 压缩。左上角原素材角标在求解前通过邻域修复清除。光学渲染可直接使用这份数据。复现有声版本时，将《Bad Apple!! feat. nomico》的对应音轨置于 data/audio.m4a。原曲作曲为 ZUN，改编及演唱版本为 Alstroemeria Records、nomico。

本项目的 Python 源码以 MIT 许可证提供。许可证适用范围为本项目编写的代码。剪影、音乐及相关原作权利归原权利人所有。
