import os
from ultralytics import YOLO


def auto_annotate(source_dir, output_dir, model_path='yolov8n.pt', conf_thresh=0.25):
    """
    使用现有的 YOLO 模型对未标注图片进行自动打轴，生成 YOLO 格式的 txt 标签。
    """
    print(f"正在加载模型 {model_path} 进行自动标注...")
    model = YOLO(model_path)

    os.makedirs(output_dir, exist_ok=True)

    images = [f for f in os.listdir(source_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    print(f"找到 {len(images)} 张图片，开始自动打标签...")

    success_count = 0

    for img_name in images:
        img_path = os.path.join(source_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        img_height, img_width = img.shape[:2]

        # 运行推理
        results = model(img, conf=conf_thresh, verbose=False)

        txt_name = os.path.splitext(img_name)[0] + '.txt'
        txt_path = os.path.join(output_dir, txt_name)

        # 提取框并转换为 YOLO 的 txt 格式 (归一化的中心点坐标和宽高)
        with open(txt_path, 'w') as f:
            for result in results:
                for box in result.boxes:
                    # 获取原图尺度的左上角和右下角坐标
                    x1, y1, x2, y2 = box.xyxy[0].tolist()

                    # 强行将所有检测到的目标归为我们需要的第 0 类 (例如统一叫 'switch')
                    # 以后在标注软件里再手动细分
                    class_id = 0

                    # YOLO 格式要求：归一化 (0~1 之间) 的 中心点X, 中心点Y, 宽, 高
                    center_x = ((x1 + x2) / 2) / img_width
                    center_y = ((y1 + y2) / 2) / img_height
                    width = (x2 - x1) / img_width
                    height = (y2 - y1) / img_height

                    # 写入 txt 文件
                    f.write(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")

        # 为了方便标注软件同级读取，顺便把原图也拷过去
        cv2.imwrite(os.path.join(output_dir, img_name), img)
        success_count += 1

    print(f"\n✅ 自动标注完成！成功处理 {success_count} 张图片。")
    print(f"现在你可以用 LabelImg 打开 {output_dir} 文件夹，开始“批改 AI 的作业”了！")


if __name__ == "__main__":
    # 假设图片在 raw_images，自动标注结果输出到 auto_labeled 文件夹
    current_dir = os.path.dirname(os.path.abspath(__file__))
    source_folder = os.path.abspath(os.path.join(current_dir, "../data/raw_images"))
    output_folder = os.path.abspath(os.path.join(current_dir, "../data/auto_labeled"))

    auto_annotate(source_folder, output_folder)