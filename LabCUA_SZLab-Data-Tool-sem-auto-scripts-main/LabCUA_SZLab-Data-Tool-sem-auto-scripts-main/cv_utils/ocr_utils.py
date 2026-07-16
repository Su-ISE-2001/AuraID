import easyocr
import numpy as np
from PIL import Image
import cv2

# 全局初始化EasyOCR阅读器（避免重复初始化提升效率）
# 可根据需求调整语言，例如仅识别中文：['ch_sim']，仅识别英文：['en']
OCR_READER = easyocr.Reader(['en'], gpu=False)


def ocr_recognize(screenshot: Image.Image, crop_region: tuple) -> str:
    """
    使用EasyOCR识别PIL Image指定裁剪区域的文字
    :param screenshot: PIL Image对象（截图/图片）
    :param crop_region: 裁剪区域归一化坐标 (left, top, right, bottom)，值范围0-1
    :return: 识别到的文字（无文字返回空字符串）
    """
    # 1. 参数合法性校验
    if not isinstance(screenshot, Image.Image):
        raise TypeError("screenshot必须是PIL Image对象")

    if not isinstance(crop_region, tuple) or len(crop_region) != 4:
        raise ValueError("crop_region必须是包含4个元素的元组：(left, top, right, bottom)")

    # 检查归一化坐标范围（0-1）
    for idx, val in enumerate(['left', 'top', 'right', 'bottom']):
        if not (0.0 <= crop_region[idx] <= 1.0):
            raise ValueError(f"{val}坐标({crop_region[idx]})超出归一化范围0-1")

    # 检查裁剪区域合法性（left < right, top < bottom）
    left, top, right, bottom = crop_region
    if left >= right or top >= bottom:
        raise ValueError("裁剪区域不合法：left必须<right，top必须<bottom")

    # 2. 将归一化坐标转换为像素坐标
    img_width, img_height = screenshot.size
    # 计算像素坐标（四舍五入为整数）
    x1 = int(round(left * img_width))
    y1 = int(round(top * img_height))
    x2 = int(round(right * img_width))
    y2 = int(round(bottom * img_height))

    # 3. 裁剪指定区域
    try:
        cropped_img = screenshot.crop((x1, y1, x2, y2))
    except Exception as e:
        raise RuntimeError(f"裁剪图片失败：{e}")

    # 4. 转换PIL Image为OpenCV格式（EasyOCR兼容格式）
    # PIL Image -> numpy array -> BGR（OpenCV默认格式）
    cropped_np = np.array(cropped_img)
    if len(cropped_np.shape) == 3 and screenshot.mode == 'BGR':
        cropped_cv = cv2.cvtColor(cropped_np, cv2.COLOR_BGR2RGB)  # # OCR use RGB data trainning
    else:
        cropped_cv = cropped_np  # 灰度图无需转换

    # 5. EasyOCR识别（关闭详细信息，仅返回文字；忽略小文字提升效率）
    try:
        # 核心识别参数：detail=0仅返回文字，min_size过滤小文字，paragraph合并段落
        ocr_result = OCR_READER.readtext(
            cropped_cv,
            detail=0,  # 0=仅返回文字列表，1=返回坐标+置信度+文字
            paragraph=True,  # 合并识别结果为段落（减少换行）
            min_size=5,  # 忽略小于5像素的文字
            contrast_ths=0.1,  # 对比度阈值，提升低对比度文字识别率
            add_margin=0.05  # 文字框边缘扩展，优化小区域识别
        )
    except Exception as e:
        raise RuntimeError(f"OCR识别失败：{e}")

    # 6. 处理识别结果（无文字返回空字符串）
    # 合并列表中的文字（处理多行会合并为一个字符串）
    recognized_text = ' '.join(ocr_result).strip() if ocr_result else ""

    return recognized_text

def ocr_find_coord(screenshot: Image.Image, crop_region: tuple, find_str: str) -> tuple[int, int]:
    """
    使用EasyOCR查找PIL Image指定裁剪区域的文字的坐标
    :param screenshot: PIL Image对象（截图/图片）
    :param crop_region: 裁剪区域归一化坐标 (left, top, right, bottom)，值范围0-1
    :return: 识别到的文字（无文字返回空字符串）
    """
    # 1. 参数合法性校验
    if not isinstance(screenshot, Image.Image):
        raise TypeError("screenshot必须是PIL Image对象")

    if not isinstance(crop_region, tuple) or len(crop_region) != 4:
        raise ValueError("crop_region必须是包含4个元素的元组：(left, top, right, bottom)")

    # 检查归一化坐标范围（0-1）
    for idx, val in enumerate(['left', 'top', 'right', 'bottom']):
        if not (0.0 <= crop_region[idx] <= 1.0):
            raise ValueError(f"{val}坐标({crop_region[idx]})超出归一化范围0-1")

    # 检查裁剪区域合法性（left < right, top < bottom）
    left, top, right, bottom = crop_region
    if left >= right or top >= bottom:
        raise ValueError("裁剪区域不合法：left必须<right，top必须<bottom")

    # 2. 将归一化坐标转换为像素坐标
    img_width, img_height = screenshot.size
    # 计算像素坐标（四舍五入为整数）
    x1 = int(round(left * img_width))
    y1 = int(round(top * img_height))
    x2 = int(round(right * img_width))
    y2 = int(round(bottom * img_height))

    # 3. 裁剪指定区域
    try:
        cropped_img = screenshot.crop((x1, y1, x2, y2))
    except Exception as e:
        raise RuntimeError(f"裁剪图片失败：{e}")

    # 4. 转换PIL Image为OpenCV格式（EasyOCR兼容格式）
    # PIL Image -> numpy array -> BGR（OpenCV默认格式）
    cropped_np = np.array(cropped_img)
    if len(cropped_np.shape) == 3 and screenshot.mode == 'BGR':
        cropped_cv = cv2.cvtColor(cropped_np, cv2.COLOR_BGR2RGB)  # # OCR use RGB data trainning
    else:
        cropped_cv = cropped_np  # 灰度图无需转换

    # 5. EasyOCR识别（关闭详细信息，仅返回文字；忽略小文字提升效率）
    try:
        # 核心识别参数：detail=0仅返回文字，min_size过滤小文字，paragraph合并段落
        ocr_result = OCR_READER.readtext(
            cropped_cv,
            detail=1,  # 0=仅返回文字列表，1=返回坐标+置信度+文字
            paragraph=True,  # 合并识别结果为段落（减少换行）
            min_size=5,  # 忽略小于5像素的文字
            contrast_ths=0.1,  # 对比度阈值，提升低对比度文字识别率
            add_margin=0.05  # 文字框边缘扩展，优化小区域识别
        )
    except Exception as e:
        raise RuntimeError(f"OCR识别失败：{e}")

    # 6. 处理识别结果（无文字返回空字符串）
    coord = (0, 0)
    for ocr_item in ocr_result:
        print(f"OCR item: {ocr_item}")
        if find_str.lower() in ocr_item[1].lower():
            coord = (np.array(ocr_item[0][2]) + np.array(ocr_item[0][0])) / 2 + np.array([x1, y1])
            coord = np.rint(coord).astype(int)
            break

    return int(coord[0]), int(coord[1])

if __name__ == "__main__":
    ocr_img = Image.open(r"D:\yp\AutoEM\code\LabCUA-Data-Tool-sem-auto-scripts\save_human_data_EBSD\20260507\auto_user_EBSD\AZtec\894d5922-b860-4422-90ac-422290ac640d\images\step_20.png")
    left_, top_, right_, bottom_ = (932 / ocr_img.width, 887 / ocr_img.height,
                                975 / ocr_img.width, 905 / ocr_img.height)
    ocr_result_ = ocr_recognize(ocr_img, (left_, top_, right_, bottom_))
    left_, top_, right_, bottom_ = (743 / ocr_img.width, 206 / ocr_img.height,
                                970 / ocr_img.width, 617 / ocr_img.height)
    coord_collect = ocr_find_coord(ocr_img, (left_, top_, right_, bottom_), 'collect')
    print(f"coord_collect = {coord_collect}")
    left_, top_, right_, bottom_ = (6 / ocr_img.width, 50 / ocr_img.height,
                                1586 / ocr_img.width, 986 / ocr_img.height)
    coord_setting = ocr_find_coord(ocr_img, (left_, top_, right_, bottom_), 'settings')
    print(f"coord_setting = {coord_setting}")
