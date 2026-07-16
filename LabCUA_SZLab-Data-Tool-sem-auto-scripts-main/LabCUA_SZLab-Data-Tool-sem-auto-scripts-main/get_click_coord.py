"""
点击图片获取坐标。运行后打开图片，左键点击即打印该图上的像素坐标和归一化坐标，按 q 退出。
"""

import cv2
import os

IMAGE_PATH = ""  # 可在此填写图片路径，留空则运行后输入


def mouse_callback(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    img = param["img"]
    w, h = img.shape[1], img.shape[0]
    x_norm = x / w
    y_norm = y / h
    print(f"像素坐标: x={x}, y={y}")
    print(f"归一化坐标: x_norm={x_norm:.6f}, y_norm={y_norm:.6f}")
    img_show = img.copy()
    cv2.circle(img_show, (x, y), 5, (0, 0, 255), -1)
    cv2.putText(img_show, f"({x},{y})", (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.imshow("image", img_show)


def main():
    path = IMAGE_PATH.strip() or input("请输入图片路径: ").strip()
    if not path or not os.path.isfile(path):
        print(f"文件不存在: {path}")
        return
    img = cv2.imread(path)
    if img is None:
        print(f"加载失败: {path}")
        return

    cv2.namedWindow("image", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("image", img.shape[1], img.shape[0])
    cv2.imshow("image", img)
    cv2.setMouseCallback("image", mouse_callback, param={"img": img})

    print("左键点击取坐标，按 q 退出。")
    while cv2.waitKey(20) & 0xFF != ord("q"):
        pass
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
