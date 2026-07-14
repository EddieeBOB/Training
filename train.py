import os
from ultralytics import YOLO

# #Default train
# if __name__ == '__main__':
#     model = YOLO('yolo26n.pt')

#     # Construct the path to data.yaml
#     data_yaml_path = os.path.join(os.path.dirname(__file__), 'Potato detection.v11i.yolo26', 'data.yaml')

#     results = model.train(data=data_yaml_path,
#                           epochs=160,
#                           batch = 64,
#                           imgsz=640,
#                           cache = 'disk',
#                           patience=50,
#                           )
    
#New Parameters
if __name__ == '__main__':
    model = YOLO('runs/detect/train-6/weights/best.pt')  # your epoch-67 checkpoint, NOT resume=True

    data_yaml_path = os.path.join(os.path.dirname(__file__), 'Potato detection.v11i.yolo26', 'data.yaml')

    results = model.train(data=data_yaml_path,
                          epochs=60,             # shorter — refining, not starting over
                          batch=64,
                          imgsz=640,
                          cache='disk',
                          patience=20,

                          lr0=0.002,              # lower than default 0.01 — fine-tuning, not from-scratch
                          warmup_epochs=2,        # shorter ramp, model is already converged

                          label_smoothing=0.05,
                          weight_decay=0.001,
                          mixup=0.15,
                          hsv_s=0.8,
                          hsv_v=0.5,
                          cos_lr=True,
                          )