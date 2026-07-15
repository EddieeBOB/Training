import os
from pyexpat import model
from ultralytics import YOLO

torchmodel = r'D:\Training\runs\detect\train\weights\best.pt'
enginemodel = r'D:\Training\runs\detect\train\weights\best.engine'
lastweights = r'D:\Training\runs\detect\train\weights\last.pt'


def default_train():
    model = YOLO('yolo26n.pt')
    data_yaml_path = os.path.join(os.path.dirname(__file__), 'potatodata', 'data.yaml')
    return model.train(data=data_yaml_path,
                        epochs=160,
                        batch=64,
                        imgsz=640,
                        cache='disk',
                        patience=50)


def resume_train():
    model = YOLO(lastweights)
    return model.train(resume=True,
                        data=r'D:\Training\potatodata\data.yaml',
                        save_dir=r'D:\Training\runs\detect\train',
                        epochs=100,
                        batch=64,
                        imgsz=640,
                        optimizer='AdamW')


def tune_train():
    model = YOLO(torchmodel)
    return model.tune(data=r'D:\Training\potatodata\data.yaml',
                       epochs=10,
                       iterations=100,
                       optimizer='AdamW',
                       batch=64,
                       plots=False,
                       save=False,
                       val=False)

def analyze_train():
    model = YOLO(enginemodel)
    return model.val(data=r'D:\Training\potatodata\data.yaml',
                     batch=64,
                     plots=True,
                     save=True)

def export_model():
    model = YOLO(torchmodel)
    return model.export(format='engine', imgsz=640, batch=64, dynamic=True, simplify=True, device='cuda:0', verbose=True, quantize=16)


def speed_test(model_path):
    model = YOLO(model_path)
    metrics = model.val(data=r'D:\Training\potatodata\data.yaml',
                         batch=64,
                         imgsz=640,
                         plots=False,
                         save=False,
                         verbose=False)
    return metrics.speed


if __name__ == '__main__':
    print(speed_test(torchmodel))
    print("----------")
    print(speed_test(enginemodel))

