// grain_size_500x.ijm
// 接收一个“单张图像的完整路径”，直接打开并停住

macro "Grain Size 500x SingleImage" {

    // 1. 获取 Python 传进来的参数（应为完整文件路径）
    path = getArgument();
    // ImageJ 中没有 null，只需要判断是否为空字符串即可
    if (path == "") {
        path = File.openDialog("请选择一张图像文件");
    }
    if (path == "") exit("未选择图像，退出。");

    print("准备打开图像: " + path);

    // 2. 打开图像
    open(path);

    // 3. 暂停让你确认已经成功打开
    waitForUser("测试：单张 500x 图像",
                "已经打开图像：\n" + path + "\n\n点击 OK 继续（稍后我们在这里加标尺和粒子分析）。");

    // 4. 这里后续再加：设置像素长度、阈值、圆度过滤等
    /*
    // 示例：设置标尺（每个像素对应的实际长度，请按你标尺填）
    run("Set Scale...", "distance=1 known=0.05 pixel=1 unit=µm");  // 例：1 像素 = 0.05 µm

    // 转灰度
    run("8-bit");
    // 自动/手动阈值
    setAutoThreshold("Otsu dark");
    run("Convert to Mask");

    // 设置测量项目
    run("Set Measurements...", "area mean perimeter feret shape redirect=None decimal=3");

    // 粒子分析：size=面积阈值(µm^2)，circularity=圆度
    run("Analyze Particles...", "size=0.2-Infinity circularity=0.7-1.0 show=Outlines display clear add");
    */

    // 5. 如果暂时只想看图，不自动关：
    // close();  // 想自动关再打开这一行
}