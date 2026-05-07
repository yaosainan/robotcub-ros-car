#!/usr/bin/env python3.6
# coding=utf-8

# YOLOv5 🚀 by Ultralytics, GPL-3.0 license

"""
Run inference on images, videos, directories, streams, etc.

Usage:
	$ python path/to/detect.py --source path/to/img.jpg --weights yolov5s.pt --img 640

"""
import rospy
from sensor_msgs.msg import Image
from std_msgs.msg import String

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn

sys.path.remove('/opt/ros/melodic/lib/python2.7/dist-packages')
sys.path.append('/home/wheeltec/catkin_workspace/install/lib/python3/dist-packages')
import cv_bridge

yolo_back_pub = 0
image_data = 0

model = 0 #yolo model
device = 0
imagesz = 0
names = 0 #detection's names
stride = 0
conf_thres=0.9
iou_thres =0.45
classes = None
agnostic_nms = False
max_det = 1
augment = False
visualize = False

front_times = 0
back_times = 0


output_path = str('/home/wheeltec/robocup_ws/src/yolov5_back/scripts/data/d_img/test.jpg')
output_path_back = str('/home/wheeltec/robocup_ws/src/yolov5_back/scripts/data/d_img/b.jpg')

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from models.experimental import attempt_load
from utils.datasets import LoadImages, LoadStreams
from utils.general import apply_classifier, check_img_size, check_imshow, check_requirements, check_suffix, colorstr, \
    increment_path, non_max_suppression, print_args, save_one_box, scale_coords, set_logging, \
    strip_optimizer, xyxy2xywh
from utils.plots import Annotator, colors
from utils.torch_utils import load_classifier, select_device, time_sync

custom_opt = {
    'weights': ROOT / 'best0313.pt',  # model.pt path(s)
    # 'weights':'/home/wheeltec/catkin_ws/src/yolov5/scripts/best.pt',
    "source": '/home/wheeltec/catkin_ws/src/yolov5/scripts/data/d_img/test.jpg',  # file/dir/URL/glob, 0 for webcam
    # 'source':ROOT / 'data/images/bus.jpg',  # file/dir/URL/glob, 0 for webcam
    'imgsz': [240, 240],  # inference size (pixels)
    'conf_thres': 0.5,  # confidence threshold
    'iou_thres': 0.45,  # NMS IOU threshold
    'max_det': 1,  # maximum detections per image
    'device': '',  # cuda device, i.e. 0 or 0,1,2,3 or cpu
    'view_img': False,  # show results
    'save_txt': False,  # save results to *.txt
    'save_conf': False,  # save confidences in --save-txt labels
    'save_crop': False,  # save cropped prediction boxes
    'nosave': True,  # do not save images/videos
    'classes': None,  # filter by class: --class 0, or --class 0 2 3
    'agnostic_nms': False,  # class-agnostic NMS
    'augment': False,  # augmented inference
    'visualize': False,  # visualize features
    'update': False,  # update all models
    'project': ROOT / 'runs/detect',  # save results to project/name
    'name': 'exp',  # save results to project/name
    'exist_ok': False,  # existing project/name ok, do not increment
    'line_thickness': 3,  # bounding box thickness (pixels)
    'hide_labels': False,  # hide labels
    'hide_conf': False,  # hide confidences
    'half': False,  # use FP16 half-precision inference
    'dnn': False,  # use OpenCV DNN for ONNX inference
}


@torch.no_grad()
def yolo_init(weights=ROOT / 'yolov5s.pt',  # model.pt path(s)
        # source=ROOT / 'data/images',  # file/dir/URL/glob, 0 for webcam
        source=ROOT / 'data/images/bus.jpg',  # file/dir/URL/glob, 0 for webcam
        imgsz=320,  # inference size (pixels)
        conf_thres=0.25,  # confidence threshold
        iou_thres=0.45,  # NMS IOU threshold
        max_det=1000,  # maximum detections per image
        device='',  # cuda device, i.e. 0 or 0,1,2,3 or cpu
        view_img=False,  # show results
        save_txt=False,  # save results to *.txt
        save_conf=False,  # save confidences in --save-txt labels
        save_crop=False,  # save cropped prediction boxes
        nosave=True,  # do not save images/videos
        classes=None,  # filter by class: --class 0, or --class 0 2 3
        agnostic_nms=False,  # class-agnostic NMS
        augment=False,  # augmented inference
        visualize=False,  # visualize features
        update=False,  # update all models
        project=ROOT / 'runs/detect',  # save results to project/name
        name='exp',  # save results to project/name
        exist_ok=False,  # existing project/name ok, do not increment
        line_thickness=3,  # bounding box thickness (pixels)
        hide_labels=False,  # hide labels
        hide_conf=False,  # hide confidences
        half=False,  # use FP16 half-precision inference
        dnn=False,  # use OpenCV DNN for ONNX inference
        ):

    global model
    global imagesz
    global names
    global stride

    rospy.loginfo("Hello")

    # Initialize
    set_logging()
    device = select_device(device)

    # Load model
    w = str(weights[0] if isinstance(weights, list) else weights)
    suffix, suffixes = Path(w).suffix.lower(), ['.pt', '.onnx', '.tflite', '.pb', '']
    check_suffix(w, suffixes)  # check weights have acceptable suffix
    model = torch.jit.load(w) if 'torchscript' in w else attempt_load(weights, map_location=device)
    stride = int(model.stride.max())  # model stride
    names = model.module.names if hasattr(model, 'module') else model.names  # get class names
    imagesz = check_img_size(imgsz, s=stride)  # check image size
    yolo_back_pub.publish('Init_OK')


def back_callback(image_msg):
    global output_path_back
    global model
    global imagesz
    global names
    global stride
    global conf_thres
    global iou_thres
    global classes
    global agnostic_nms
    global max_det
    global augment
    global visualize
    global img_sub_back
    global back_times

    cv_image = cv_bridge.CvBridge().imgmsg_to_cv2(image_msg, "bgr8")
    # compress image
    cv_image = cv2.resize(cv_image, (320, 256), interpolation=cv2.INTER_AREA)
    # image_data = cv2.imencode('.jpg', cv_image)[1]
    cv2.imencode(output_path_back, cv_image)[1].tofile(output_path_back)

    # Dataloader
    dataset = LoadImages(output_path_back, img_size=imagesz, stride=stride, auto=True)

    # Run inference
    model(torch.zeros(1, 3, *imagesz).to(device).type_as(next(model.parameters())))  # run once

    dt, seen = [0.0, 0.0, 0.0], 0
    for path, img, im0s, vid_cap in dataset:
        t1 = time_sync()
        img = torch.from_numpy(img).to(device)
        img = img / 255.0  # 0 - 255 to 0.0 - 1.0
        if len(img.shape) == 3:
            img = img[None]  # expand for batch dim
        t2 = time_sync()
        dt[0] += t2 - t1

        # Inference
        pred = model(img, augment=augment, visualize=visualize)[0]
        t3 = time_sync()
        dt[1] += t3 - t2

        # NMS
        pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det)
        dt[2] += time_sync() - t3

        # Process predictions
        for i, det in enumerate(pred):  # per image
            seen += 1
            p, s, im0, frame = path, '', im0s.copy(), getattr(dataset, 'frame', 0)

            if len(det):
                # Rescale boxes from img_size to im0 size
                #det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()

                # Print results
                for c in det[:, -1].unique():
                    # Publish detect result
                    result = names[int(c)]
                    if result == 'Park': # back_cam only publish result of 'Park'
                        result = 'bPark'
                        yolo_back_pub.publish(result)
                        rospy.loginfo(result)
                    else :
                        pass
            rospy.loginfo("Detection Finished")
            os.remove('/home/wheeltec/robocup_ws/src/yolov5_back/scripts/data/d_img/b.jpg')


def main():
    global yolo_back_pub
    check_requirements(exclude=('tensorboard', 'thop'))

    #发布者yolov5_back/yolo_result
    yolo_back_pub = rospy.Publisher('yolov5_back/yolo_result', String, queue_size=1)  # yolo_back_pub node publisher Initialize
    rospy.loginfo("Node Initialization Finished")
    yolo_init(**custom_opt)
    #img_sub = rospy.Subscriber('usb_cam/image_raw', Image, callback, queue_size=1)

    #订阅者back_usb_cam/image_raw
    img_back_sub = rospy.Subscriber('back_usb_cam/image_raw', Image, back_callback, queue_size=1)
    rospy.spin()


if __name__ == "__main__":
    rospy.init_node('Yolov5publisher_back', anonymous=True)
    main()
