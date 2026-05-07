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

import message_filters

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

yolo_pub = 0
image_data = 0

model = 0 #yolo model
device = 0
imagesz = 0
names = 0 #detection's names
stride = 0
conf_thres=0.89
iou_thres =0.45
classes = None
agnostic_nms = False
max_det = 2
augment = False
visualize = False

front_times = 0
back_times = 0

# output_path = str('/home/wheeltec/robocup_ws/src/yolov5/scripts/data/d_img/test.jpg')

output_path_front = str('/home/wheeltec/robocup_ws/src/yolov5/scripts/data/d_img/1f.jpg')
output_path_back = str('/home/wheeltec/robocup_ws/src/yolov5/scripts/data/d_img/2b.jpg')
output_path = str('/home/wheeltec/robocup_ws/src/yolov5/scripts/data/d_img')

custom_opt = {
    'weights': ROOT / 'best_0817.pt',  # model.pt path(s)
    # 'weights':'/home/wheeltec/catkin_ws/src/yolov5/scripts/best.pt',
    "source": '/home/wheeltec/catkin_ws/src/yolov5/scripts/data/d_img/test.jpg',  # file/dir/URL/glob, 0 for webcam
    # 'source':ROOT / 'data/images/bus.jpg',  # file/dir/URL/glob, 0 for webcam
    #'imgsz': [320, 240],  # inference size (pixels)
    'imgsz': [320, 320],
    'conf_thres': 0.89,  # confidence threshold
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

#@torch.no_grad()：这是一个装饰器，用于确保在装饰的函数内部禁用梯度计算，以提高推理效率。
@torch.no_grad()
#yolo_init 函数：这个函数初始化 YOLOv5 模型，加载权重，设置各种参数，然后发布 "Init_OK" 消息以指示初始化完成。
def yolo_init(weights=ROOT / 'yolov5s.pt',  # model.pt path(s)
        # source=ROOT / 'data/images',  # file/dir/URL/glob, 0 for webcam
        source=ROOT / 'data/images/bus.jpg',  # file/dir/URL/glob, 0 for webcam
        imgsz=256,  # inference size (pixels) 192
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
    model.half()
    stride = int(model.stride.max())  # model stride
    names = model.module.names if hasattr(model, 'module') else model.names  # get class names
    imagesz = check_img_size(imgsz, s=stride)  # check image size
    yolo_pub.publish('Init_OK')
#sync_callback 函数：这个函数似乎是一个 ROS 消息回调函数，处理图像数据，进行目标检测并发布检测结果。
#首先，将传入的图像消息 (Img_sub) 转换成 OpenCV 图像格式。
#图像进行压缩，然后将压缩后的图像写入到文件 output_path_front 中。
#创建一个数据加载器 (dataset)，加载压缩后的图像。
#运行 YOLOv5 模型进行推理，获取预测结果 (pred)。
#使用非最大抑制 (non_max_suppression) 对预测结果进行后处理，过滤掉重叠的检测框。
#对检测结果进行处理，并根据检测到的物体类型发布 ROS 消息。
#处理后向图像 (Img_sub_back) 的逻辑与前向图像类似。
def sync_callback(Img_sub, Img_sub_back):
    global output_path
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
    #yolo_pub.publish("hello there")
    cv_image_front = cv_bridge.CvBridge().imgmsg_to_cv2(Img_sub, "bgr8")
    #cv_image_back = cv_bridge.CvBridge().imgmsg_to_cv2(Img_sub_back, "bgr8")
    # compress image

    cv_image_front = cv2.resize(cv_image_front, (256, 256), interpolation=cv2.INTER_AREA)
    #cv_image_back = cv2.resize(cv_image_back, (256, 256), interpolation=cv2.INTER_AREA)
    # FRom here

    cv2.imencode(output_path_front, cv_image_front)[1].tofile(output_path_front)
    #cv2.imencode(output_path_back, cv_image_back)[1].tofile(output_path_back)

    # cv2.imwrite(r"/home/wheeltec/catkin_ws/src/yolov5/scripts/data/",image_data)
    # image_data = cv2.imencode('.jpg', cv_image)[1].tostring()
    #rospy.loginfo("receive pic from cam")

    # Dataloader
    dataset = LoadImages(output_path, img_size=imagesz, stride=stride, auto=True)

    # Run inference
    model(torch.zeros(1, 3, *imagesz).to(device).type_as(next(model.parameters())))  # run once

    pic = 0
    for path, img, im0s, vid_cap in dataset:
        pic += 1
        img = torch.from_numpy(img).to(device)
        img = img.half()
        img = img / 255.0  # 0 - 255 to 0.0 - 1.0
        if len(img.shape) == 3:
            img = img[None]  # expand for batch dim

        # Inference
        pred = model(img, augment=augment, visualize=visualize)[0]

        # NMS
        pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det)
        #前置摄像头图像用于检测停车位，后置摄像头图像用于检测障碍物。
        if(pic == 1):#front pic
            # Process predictions
            #result_f , y_det , count = ['Nl','Nl'] ,[0.0,0.0] , 0
            for i, det in enumerate(pred):  # per image
                #p, s, im0, frame = path, '', im0s.copy(), getattr(dataset, 'frame', 0)
                if len(det):
                    # Print results
                    #rospy.loginfo(det)
                    '''for x1, y1, x2, y2, conf, c in  reversed(det):
                        y_det[count] =  y1 + y2
                        result_f[count] = names[int(c)]
                        if result_f[count] == 'Park':
                            result_f[count] = 'dPark'
                        else :
                            result_f[count] = result_f[count]
                        count += 1
                    if count == 1:
                        rospy.loginfo(result_f[0])
                        yolo_pub.publish(result_f[0])
                    elif count == 2:
                    #choose the nearest det to publish
                        if y_det[0] > y_det[1]:
                            rospy.loginfo(result_f[0])
                            yolo_pub.publish(result_f[0])
                        else:
                            rospy.loginfo(result_f[1])
                            yolo_pub.publish(result_f[1])'''
                    for x1, y1, x2, y2, conf, c in  reversed(det):
                        result = names[int(c)]
                        if result == 'Park':
                            result = 'dPark'
                            rospy.loginfo(result)
                            yolo_pub.publish(result)
                        else :
                            result = result
                            #if x2 - x1 > 25:
                            if x2 - x1 > imagesz[0]*22/256:
                                rospy.loginfo(result)
                                yolo_pub.publish(result)
                    #os.remove('/home/wheeltec/robocup_ws/src/yolov5/scripts/data/d_img/1f.jpg')
        else:#back pic
            for i, det in enumerate(pred):  # per image
                #p, s, im0, frame = path, '', im0s.copy(), getattr(dataset, 'frame', 0)
                if len(det):
                    # Print results
                    for c in det[:, -1].unique():
                        # Publish detect result
                        # result=f'{names[int(c)]}'
                        result = names[int(c)]
                        if result == 'Park':
                            result = 'bPark'
                            rospy.loginfo(result)
                            yolo_pub.publish(result)
                        else:
                            pass
                #os.remove('/home/wheeltec/robocup_ws/src/yolov5/scripts/data/d_img/b.jpg')                
        #rospy.loginfo("Detection Finished")
    #os.remove('/home/wheeltec/robocup_ws/src/yolov5/scripts/data/d_img/1f.jpg')
    #os.remove('/home/wheeltec/robocup_ws/src/yolov5/scripts/data/d_img/2b.jpg')
            

def main():
    global yolo_pub
    check_requirements(exclude=('tensorboard', 'thop'))

    #发布者yolov5/yolo_result
    yolo_pub = rospy.Publisher('yolov5/yolo_result', String, queue_size=1)  # yolo_pub node publisher Initialize
    rospy.loginfo("Node Initialization Finished")
    yolo_init(**custom_opt)

    # img_sub = rospy.Subscriber('usb_cam/image_raw', Image, callback, queue_size=1)


    #订阅者usb_cam/image_raw   back_usb_cam/image_raw
    img_sub = message_filters.Subscriber('usb_cam/image_raw', Image, queue_size=1, buff_size=110592*10)
    img_back_sub = message_filters.Subscriber('back_usb_cam/image_raw', Image, queue_size=1, buff_size=110592*10)
    sync = message_filters.ApproximateTimeSynchronizer([img_sub,img_back_sub],10,0.3,allow_headerless=False)
    sync.registerCallback(sync_callback)
    rospy.spin()


if __name__ == "__main__":
    rospy.init_node('Yolov5publisher', anonymous=True)
    main()
