import numpy as np


class DepthEstimator:
    def __init__(self, window_size=5):
        """
        初始化深度提取器。
        :param window_size: 采样的窗口大小。默认为 5，即读取中心点周围 5x5 像素的区域。
                            使用区域采样可以有效避免单点反光或死像素（深度为0）导致的严重误差。
        """
        self.window_size = window_size
        self.half_window = window_size // 2

    def get_depth(self, depth_frame, center_x, center_y):
        """
        从深度图像中安全地提取指定坐标的深度值。
        :param depth_frame: 对齐后的深度图像帧 (numpy array，通常是 16-bit)
        :param center_x: 目标的 2D 像素 X 坐标
        :param center_y: 目标的 2D 像素 Y 坐标
        :return: 有效的深度值（通常单位是毫米 mm）。如果提取失败返回 None。
        """
        # 获取图像的边界尺寸
        height, width = depth_frame.shape

        # 1. 边界安全检查：确保我们要截取的窗口不会超出图片边缘
        x_min = max(0, center_x - self.half_window)
        x_max = min(width, center_x + self.half_window + 1)
        y_min = max(0, center_y - self.half_window)
        y_max = min(height, center_y + self.half_window + 1)

        # 2. 截取 ROI (Region of Interest) 区域
        roi_depths = depth_frame[y_min:y_max, x_min:x_max]

        # 3. 过滤掉无效的深度值 (深度为 0 的像素通常表示红外光被吸收或反射失败)
        valid_depths = roi_depths[roi_depths > 0]

        # 4. 计算并返回中位数深度
        if len(valid_depths) > 0:
            # 使用中位数比平均值更抗噪，能有效屏蔽极端的错误高值或低值
            median_depth = np.median(valid_depths)
            return float(median_depth)
        else:
            print(f"[警告] 坐标 ({center_x}, {center_y}) 附近无有效深度数据！可能反光严重或超出量程。")
            return None


# 独立测试模块：模拟一张深度图来验证我们的算法
if __name__ == "__main__":
    print("[测试] 正在初始化 DepthEstimator...")
    estimator = DepthEstimator(window_size=5)

    # 模拟一张 640x480 的深度图 (使用 16-bit 整数，这也是 RealSense 等相机的标准输出格式)
    # 假设背景深度都是 1000mm (1米)
    mock_depth_frame = np.ones((480, 640), dtype=np.uint16) * 1000

    # 模拟一个我们在 (320, 240) 发现的面板开关，真实深度是 500mm
    # 我们故意在中心点及其周围撒一些 0 (死像素) 和极端的噪点
    mock_depth_frame[238:243, 318:323] = 500
    mock_depth_frame[240, 320] = 0  # 致命死像素
    mock_depth_frame[239, 319] = 2000  # 极端干扰噪点
    mock_depth_frame[241, 321] = 0  # 另一个死像素

    test_x, test_y = 320, 240
    print(f"\n[测试] 目标中心坐标: X={test_x}, Y={test_y}")
    print(f"[测试] 模拟相机传回的 ROI 区域 (包含死像素 0 和噪点 2000):\n{mock_depth_frame[238:243, 318:323]}")

    # 开始提取
    extracted_depth = estimator.get_depth(mock_depth_frame, test_x, test_y)

    if extracted_depth is not None:
        print(f"\n[成功] 滤波提取后的最终安全深度: {extracted_depth} mm")
        print("-> 可以看到，算法成功过滤了 0 和 2000，稳稳抓住了真实的 500mm！")
    else:
        print("\n[失败] 提取不到深度！")