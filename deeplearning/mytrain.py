from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO(r"yolo11n.pt")

    model.train(
        data="data.yaml",
        epochs=1,
        batch=16,
        imgsz=640,
        workers=8,
        cache=False,
        amp=False,
        # val=False,
    )