import numpy as np


class CoordTransformer:
    def __init__(self, fx=385.0, fy=385.0, cx=320.0, cy=240.0):
        """
        初始化坐标转换器。
        :param fx: X轴焦距 (Focal length x)
        :param fy: Y轴焦距 (Focal length y)
        :param cx: 光学中心X坐标 (Principal point x)
        :param cy: 光学中心Y坐标 (Principal point y)

        注意：这里的默认值只是基于常见的 640x480 分辨率摄像头的估算值。
        在真实物理设备上，必须通过深度相机的 SDK (如 RealSense 的 get_intrinsics)
        或者 OpenCV 标定获取真实的内参矩阵，并在这里替换掉默认值！
        """
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)

    def pixel_to_3d(self, pixel_x, pixel_y, depth_mm):
        """
        将 2D 像素坐标和深度值转换为相机坐标系下的 3D 物理坐标。
        :param pixel_x: 目标的 2D 像素 X 坐标
        :param pixel_y: 目标的 2D 像素 Y 坐标
        :param depth_mm: 目标在 Z 轴上的物理深度（单位：毫米）
        :return: (X, Y, Z) 三维坐标元组（单位：毫米）。失败时返回 None。
        """
        if depth_mm is None or depth_mm <= 0:
            print("[错误] 无效的深度值，无法进行 3D 转换！")
            return None

        # 核心逆运算公式
        x_3d = (pixel_x - self.cx) * depth_mm / self.fx
        y_3d = (pixel_y - self.cy) * depth_mm / self.fy
        z_3d = float(depth_mm)

        return (x_3d, y_3d, z_3d)


# 独立测试模块：验证我们的坐标转换数学逻辑
if __name__ == "__main__":
    print("[测试] 正在初始化 CoordTransformer...")

    # 假设我们拿到了一台标定过的深度相机，填入它的真实内参
    transformer = CoordTransformer(fx=386.5, fy=386.5, cx=320.5, cy=241.0)

    # 模拟前两个模块传过来的数据
    # 1. YOLO 告诉我们目标在画面正中央偏右一点 (350, 240)
    # 2. DepthEstimator 告诉我们目标的深度是 500 mm
    test_u, test_v = 350, 240
    test_depth = 500.0

    print(f"\n[测试] 模拟输入数据: 像素坐标 U={test_u}, V={test_v}, 深度 Z={test_depth} mm")

    # 开始转换升维
    result_3d = transformer.pixel_to_3d(test_u, test_v, test_depth)

    if result_3d:
        x, y, z = result_3d
        print(f"\n[成功] 转换后的 3D 物理坐标为 (相机坐标系):")
        print(f"       X = {x:.2f} mm  (正数表示目标在相机中心偏右)")
        print(f"       Y = {y:.2f} mm  (这里接近 0，说明目标与相机中心高度基本持平)")
        print(f"       Z = {z:.2f} mm  (直线深度)")