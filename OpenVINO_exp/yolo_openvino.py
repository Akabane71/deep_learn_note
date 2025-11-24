# 使用 OpenVINO 进行 YOLO 模型推理，实验设备采用的是 CPU / NPU
from pathlib import Path
import openvino as ov

def total_infer_time(infer_func):
    import time

    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = infer_func(*args, **kwargs)
        end_time = time.time()
        print(f"Inference time: {end_time - start_time:.4f} seconds")
        return result

    return wrapper

'''
    推理速度 84ms 左右
'''
def use_cpu():
    """用纯 CPU + PyTorch 权重做一次图片推理"""
    from PIL import Image
    from ultralytics import YOLO

    POSE_MODEL_NAME = "yolo11n-pose"
    IMAGE_PATH = "OpenVINO_exp/bus.jpg"

    pose_model = YOLO(f"OpenVINO_exp/{POSE_MODEL_NAME}.pt")
    res = pose_model(IMAGE_PATH)
    img = Image.fromarray(res[0].plot()[:, :, ::-1])
    img.show()


'''
    推理速度在 54ms 左右
'''
def use_npu():
    """用 OpenVINO + NPU 对单张图片做 pose 推理"""
    import cv2
    from ultralytics import YOLO

    ov_model_dir = "OpenVINO_exp/yolo11n-pose_openvino_model"  # 你的 OpenVINO 模型目录
    model = YOLO(ov_model_dir, task="pose")

    device = "intel:npu"  # 或 "intel:cpu" / "intel:gpu"
    img_path = "OpenVINO_exp/bus.jpg"
    img = cv2.imread(img_path)
    assert img is not None, f"无法读取图片: {img_path}"

    results = model(img, device=device)
    res = results[0]

    # 打印检测结果信息
    boxes = res.boxes.xyxy.cpu().numpy()
    scores = res.boxes.conf.cpu().numpy()
    classes = res.boxes.cls.cpu().numpy()
    names = res.names

    kpts_xy = res.keypoints.xy.cpu().numpy()
    kpts_conf = res.keypoints.conf.cpu().numpy()

    print(f"检测到 {len(boxes)} 个目标")
    for i, box in enumerate(boxes):
        cls_id = int(classes[i])
        label = names.get(cls_id, str(cls_id))
        score = scores[i]
        print(f"目标 {i}: {label}, score={score:.3f}, box={box.tolist()}")

        print("  前 3 个关键点坐标和置信度：")
        for j in range(min(3, kpts_xy.shape[1])):
            x, y = kpts_xy[i, j]
            c = kpts_conf[i, j]
            print(f"    kpt{j}: ({x:.1f}, {y:.1f}), conf={c:.3f}")

    vis_img = res.plot()
    cv2.imwrite("OpenVINO_exp/result_pose.jpg", vis_img)
    print("结果已保存到 OpenVINO_exp/result_pose.jpg")


def use_npu_video(
    source=0,
    device="intel:npu",
    show_fps=True,
):
    """
    使用 OpenVINO + YOLO11 pose 对摄像头或视频文件连续推理
    source=0 表示默认摄像头，也可以传 'video.mp4'
    """
    import cv2
    from ultralytics import YOLO
    import time

    ov_model_dir = "OpenVINO_exp/yolo11n-pose_openvino_model"
    model = YOLO(ov_model_dir, task="pose")

    # 用你写的装饰器给 model.__call__ 计时
    timed_infer = total_infer_time(model.__call__)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频源: {source}")

    # 计算 FPS 用
    fps = 0.0
    last_t = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("视频读取结束 / 读取失败")
            break

        # 推理：这里用 timed_infer，这样每一帧的推理时间都会打印出来
        # 注意：timed_infer 的调用方式和 model 一样
        results = timed_infer(frame, device=device)
        res = results[0]

        # 可视化（bbox + skeleton + keypoints）
        vis_frame = res.plot()  # BGR

        # 计算 & 显示 FPS
        if show_fps:
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / (now - last_t + 1e-9))
            last_t = now
            cv2.putText(
                vis_frame,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow("YOLO11 Pose OpenVINO", vis_frame)
        # 按 q 退出
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # 单张图片 CPU（原始 PyTorch）
    use_cpu()

    # 单张图片 NPU + OpenVINO
    use_npu()

    # 摄像头 / 视频流 NPU + OpenVINO
    # source=0 用摄像头，或者改成 "OpenVINO_exp/video.mp4"
    device = "intel:npu"  # "intel:cpu" / "intel:gpu"
    # device = "intel:cpu"
    # use_npu_video(source=0, device=device)
