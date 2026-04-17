import os
from ultralytics import YOLO


class ObjectDetector:
    def __init__(self, model_path='yolov8n.pt'):
        """
        初始化目标检测器。
        :param model_path: 模型权重路径。默认使用官方轻量级 yolov8n.pt。
                           等后期训练好施耐德面板专属模型后，改为对应 best.pt 的路径。
        """
        print(f"[视觉模块] 正在加载模型: {model_path} ...")
        # 加载 YOLOv8 模型
        self.model = YOLO(model_path)
        print("[视觉模块] 模型加载完成！")

    def detect_objects(self, frame):
        """
        对输入的图像帧进行推理，提取核心数据，并绘制可视化结果。
        :param frame: OpenCV 格式的图像帧 (numpy array)
        :return: processed_frame (画好框的图像), detected_objects (包含坐标和类别的字典列表)
        """
        # 执行推理，verbose=False 防止终端被推理日志刷屏
        results = self.model(frame, verbose=False)

        detected_objects = []

        # 遍历推理结果
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # 获取边界框坐标 (x1:左上角X, y1:左上角Y, x2:右下角X, y2:右下角Y)
                x1, y1, x2, y2 = box.xyxy[0].int().tolist()

                # 计算目标的二维像素中心点坐标 (之后对接机械臂 3D 转换的关键数据)
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                # 获取置信度和类别
                conf = box.conf[0].item()
                cls_id = int(box.cls[0].item())
                cls_name = self.model.names[cls_id]

                # 将关键信息结构化，方便后续状态机和机械臂调用
                detected_objects.append({
                    'class_name': cls_name,
                    'confidence': conf,
                    'center_2d': (center_x, center_y),
                    'bbox': (x1, y1, x2, y2)
                })

                # --- 可视化绘制 ---
                # 画框 (绿色边框)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # 画中心点 (红色实心圆)
                cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
                # 添加文字标签
                text = f"{cls_name} {conf:.2f}"
                cv2.putText(frame, text, (x1, max(10, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        return frame, detected_objects


# 独立测试模块：直接调用你们放在 raw_images 里的照片进行测试
if __name__ == "__main__":
    # 获取项目根目录 (假设当前文件在 src/perception/ 下)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, "../../"))

    # 构造测试图片的相对路径 (请在测试前确保该路径下有这张图片)
    test_image_path = os.path.join(project_root, "data", "raw_images", "test_panel.jpg")

    detector = ObjectDetector()

    if os.path.exists(test_image_path):
        print(f"[测试] 正在读取测试图片: {test_image_path}")
        # 读取图片
        frame = cv2.imread(test_image_path)

        # 将图片送入检测器
        processed_frame, objects = detector.detect_objects(frame)

        # 打印提取到的核心数据
        print(f"[测试] 共检测到 {len(objects)} 个目标。")
        for i, obj in enumerate(objects):
            print(
                f"  目标 {i + 1}: 类别={obj['class_name']}, 中心坐标={obj['center_2d']}, 置信度={obj['confidence']:.2f}")

        # 显示处理后的图片
        cv2.imshow('YOLOv8 Vision Test - Image', processed_frame)
        print("[测试] 按任意键关闭图片窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print(f"[错误] 找不到测试图片！请把拍好的面板照片重命名为 'test_panel.jpg' 并放在: \n{test_image_path}")