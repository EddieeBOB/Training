from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r'D:\Training\runs\detect\train-6\weights\last.pt')
    results = model.train(resume=True)
