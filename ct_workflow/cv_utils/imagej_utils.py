"""
ImageJ 相关工具函数：用于在自动拍照流程结束后，
调用 ImageJ 对指定目录下的 500 倍图像做晶粒度统计。

使用：
- IMAGEJ_EXE: 本机 ImageJ 可执行文件路径，需要根据实际安装位置修改；
- IMAGEJ_GRAIN_MACRO: 针对 500x 图像的宏脚本，需要你在 ImageJ 中录制/编写好；
- GRAIN_IMAGE_DIR: 500x 图像所在目录，一般与 SU8600 的保存目录一致。
"""

import os
import subprocess
import logging

logger = logging.getLogger(__name__)


# ============ 配置区（根据你本机环境修改） ============
# ImageJ 可执行文件路径（已根据你本机设置）
IMAGEJ_EXE = r"G:\ij154-win-java8\ImageJ\ImageJ.exe"
# 宏脚本路径：当前放在项目根目录下的 grain_size_500x.ijm
CURR_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGEJ_GRAIN_MACRO = os.path.join(CURR_DIR, "..", "grain_size_500x.ijm")
# 要处理的单张 500x 图像完整路径
GRAIN_IMAGE_PATH = r"E:\zcy\20251119130047.png"


def run_grain_size_analysis_for_500x_images():
    """
    调用 ImageJ 对 500 倍拍摄图像做晶粒度统计。

    典型调用位置：所有自动拍照流程完成之后调用一次。
    """
    exe_path = IMAGEJ_EXE
    macro_path = os.path.abspath(IMAGEJ_GRAIN_MACRO)
    img_path = GRAIN_IMAGE_PATH

    print("[DEBUG] exe_path   =", exe_path)
    print("[DEBUG] macro_path =", macro_path)
    print("[DEBUG] img_path  =", img_path)

    if not os.path.isfile(exe_path):
        logger.info(f"[ImageJ] 未找到 ImageJ 可执行文件: {exe_path}，跳过晶粒度统计")
        return
    if not os.path.isfile(macro_path):
        logger.info(f"[ImageJ] 未找到晶粒度宏脚本: {macro_path}，请先在 ImageJ 中录制/保存该宏")
        return
    if not os.path.isfile(img_path):
        logger.info(f"[ImageJ] 图像文件不存在: {img_path}，跳过晶粒度统计")
        return

    try:
        logger.info(f"[ImageJ] 启动 ImageJ 宏处理单张 500x 图像: {img_path}")
        # 调用方式：ImageJ.exe -macro 宏路径 "参数(这里传单张图像完整路径)"
        subprocess.Popen(
            [exe_path, "-macro", macro_path, img_path]
        )
    except Exception as e:
        logger.info(f"[ImageJ] 调用 ImageJ 失败: {e}")


if __name__ == "__main__":
    print("[ImageJ] 测试调用 run_grain_size_analysis_for_500x_images()")
    run_grain_size_analysis_for_500x_images()
    print("[ImageJ] 测试调用结束")