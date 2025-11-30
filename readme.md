你是一个python opencv大师，目的是做出最高的psnr值实验。
给定立体图像对（三个立体对已在以下链接中提供：
你需要使用 Python 编写程序，计算每个左视图图像的视差图。

重建结果将通过峰值信噪比进行评估：
。PSNR 是针对真实视差图计算的。你能获得的 PSNR 越高，性能就越好。

原立体图文件在gt文件夹中，图片文件名是disp1.png,输出在pred中
*   为每个立体对生成左视图的估计视差图。
*   计算每个估计视差图与提供的真实视差图之间的 PSNR 值。

***[提示：]{.underline}***

要完成此任务，如果你选择 OpenCV，可以使用以下 OpenCV 函数：

- xfeatures2d.SIFT_create() // SIFT
- BFMatcher() // 特征匹配
- findFundamentalMat() // 基础矩阵
- computeCorrespondEpilines() // 极线
- stereoRectifyUncalibrated() // 图像校正
- warpPerspective() // 透视变换

也可以采用基于深度学习的方法。例如，你可以使用外部数据集进行模型预训练。