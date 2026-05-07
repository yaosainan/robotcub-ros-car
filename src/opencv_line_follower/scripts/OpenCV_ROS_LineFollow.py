#!/usr/bin/env python2.7
# coding=utf-8
# 1.编译器声明和2.编码格式声明
# 1:为了防止用户没有将python安装在默认的/usr/bin目录，系统会先从env(系统环境变量)里查找python的安装路径，再调用对应路径下的解析器完成操作，也可以指定python3
# 2:Python.X 源码文件默认使用utf-8编码，可以正常解析中文，一般而言，都会声明为utf-8编码

import rospy  # 引用ROS的Python接口功能包
import time
import cv2, cv_bridge  # 引用opencv功能包。cv_bridge是ROS图像消息和OpenCV图像之间转换的功能包
import numpy as np  # 引用数组功能包
from sensor_msgs.msg import Image  # 引用ROS内的图片消息格式
from geometry_msgs.msg import Twist  # 引用ROS的速度消息格式
from std_msgs.msg import String
from std_msgs.msg import Float32
from simple_follower.msg import position as PositionMsg
from enum import Enum

count=0

class DetObj(Enum):
    Nothing = 0
    Turn_left = 1
    Turn_right = 2
    Go_straight = 3
    Park = 4
    U_turn = 5
    sPark = 6
    dPark = 7
    bPark = 8

# 高斯滤波核大小
blur_ksize = 5

# 掩膜参数 
# The Region of Interest is an isosceles trapezoid
# x-The single hidden length in x direction of maximun, y-The hidden height in y direction of maximun
roi_x_forward = 10
roi_y_forward = 120

roi_x_back = 25
roi_y_back = 170


# Canny边缘检测高低阈值
canny_lth = 100
canny_hth = 250

# 霍夫变换参数
rho = 1
theta = np.pi / 180
threshold = 35
min_line_len = 40
max_line_gap = 40


# 斜率检测参数
slope_threshold_min = 0.2
slope_threshold_max = 10

# 间距参数
distance_threshold = 5

# 车道在画面中的长度
D = 400


image_sub = 0
image_sub_back = 0
cmd_vel_pub = 0
yolov5 = 0

yolo_init_flag = False
#yolo_init_flag = True
detection = DetObj.Nothing
#detection = DetObj.bPark
#detection = DetObj.U_turn

#detection = DetObj.sPark
#detection = 'Turn_left'
#detection = 'Turn_right'
stop_flag = True
detect_executed_flag = False

block_distance = 0
block_angle = 0
block_stop_flag = False
bPark_stop_flag = False
dPark_stop_flag = False
#sPark_begin_flag = False

twist = 0

frame_cnt = 0
buffer_1 = 0
last_Turn_error = 0
Turn_error_tresh = 15


times = 0
exc_time = [-1.0,-1.0]
color_dist = {'red': {'Lower': np.array([0, 60, 60]), 'Upper': np.array([6, 255, 255])},
              'blue': {'Lower': np.array([100, 80, 46]), 'Upper': np.array([124, 255, 255])},
              'green': {'Lower': np.array([35, 43, 35]), 'Upper': np.array([90, 255, 255])},
              }

def roi_mask(img, corner_points):
    # 创建掩膜
    mask = np.zeros_like(img)
    cv2.fillPoly(mask, corner_points, 255)

    masked_img = cv2.bitwise_and(img, mask)
    return masked_img


def hough_lines(img, rho, theta, threshold, min_line_len, max_line_gap):
    # 统计概率霍夫直线变换
    lines = cv2.HoughLinesP(img, rho, theta, threshold,
                            minLineLength=min_line_len, maxLineGap=max_line_gap)
    return lines


def draw_lines(img, lines, color, thickness=1):
    for line in lines:
        for x1, y1, x2, y2 in line:
            cv2.line(img, (x1, y1), (x2, y2), color, thickness)


def choose_lines(lines, slope_threshold_min, slope_threshold_max):
    # a. 划分左右车道
    # b. ignore the lines out of the slope range
    # print(len(lines))
    left_lines, right_lines = [], []
    for line in lines:
        for x1, y1, x2, y2 in line:
            if x1 != x2:
                k = float(y1 - y2) / (x1 - x2)
                if slope_threshold_min < abs(k) < slope_threshold_max:
                    if k < 0:
                        left_lines.append(line)
                    elif k > 0:
                        right_lines.append(line)
                    else:
                        continue
                else:
                    continue
            else:
                continue
    return left_lines, right_lines


def select_points(rows, line_list, distance_threshold):  # 在图像中选出最密集的直线，删除零散的直线
    max_count = 0
    xmin_points = [(x2 - x1) / (y2 - y1) * (rows - y1) + x1 for line in line_list for x1, y1, x2, y2 in line]
    standard_num = xmin_points[0]
    for i in range(0, len(xmin_points), 1):
        count = 0
        for points in xmin_points:
            if xmin_points[i] - distance_threshold < points < xmin_points[i] + distance_threshold:
                count = count + 1
        if count > max_count:
            standard_num = xmin_points[i]
            max_count = count
    list_del_index = []
    for i in range(0, len(xmin_points), 1):
        if xmin_points[i] < standard_num - distance_threshold or xmin_points[i] > standard_num + distance_threshold:
            list_del_index.append(i)
    counter = 0
    if len(list_del_index) > 0:
        for index in list_del_index:
            index = index - counter
            line_list.pop(index)
            counter += 1


def least_squares_fit(point_list, ymin, ymax):
    # 最小二乘法拟合
    x = [p[0] for p in point_list]
    y = [p[1] for p in point_list]

    # polyfit第三个参数为拟合多项式的阶数，所以1代表线性
    fit = np.polyfit(y, x, 1)
    fit_fn = np.poly1d(fit)  # 获取拟合的结果

    xmin = int(fit_fn(ymin))
    xmax = int(fit_fn(ymax))

    return [(xmin, ymin), (xmax, ymax)]


# 色块识别函数，参数：图片，颜色，图块面积，返回值：中心点y坐标值
def color_detect(cv_image_colordet,color,area):
    global color_dist
    rect_y = 0
    glob_area = 0
    gs_frame = cv2.GaussianBlur(cv_image_colordet, (5, 5), 0)  # 高斯模糊
    hsv = cv2.cvtColor(gs_frame, cv2.COLOR_BGR2HSV)  # 转化成HSV图像
    erode_hsv = cv2.erode(hsv, None, iterations=2)  # 腐蚀 粗的变细
    inRange_hsv = cv2.inRange(erode_hsv, color_dist[color]['Lower'], color_dist[color]['Upper'])
    cnts = cv2.findContours(inRange_hsv.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2] # cnts为所有色块轮廓坐标值
    if len(cnts) != 0:
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) > area:
            find_flag = True
            glob_area = cv2.contourArea(c)
            rect = cv2.minAreaRect(c)
            rect_x, rect_y = rect[0]
        else:
            find_flag = False
    else:
        find_flag = False
    return rect_y,find_flag,glob_area


def lidar_callback(data):  # 订阅者接受到消息后的回调函数
    global block_distance
    global block_angle # left-negative right-positive forward-abs_value=3.14 backward-abs_value=0
    global block_stop_flag
    global bPark_stop_flag
    global dPark_stop_flag
    block_distance = data.distance
    block_angle = data.angleX
    if detection != DetObj.bPark and detection != DetObj.dPark:
        if block_distance < 0.68 and abs(block_angle) > 2.0:
            block_stop_flag = True
        else:
            block_stop_flag = False
    elif detection == DetObj.bPark:
        if block_distance < 0.55 and block_angle > -1 and block_angle < 0:
            bPark_stop_flag = True
        '''else:
            bPark_stop_flag = False'''
    elif detection == DetObj.dPark:
        if block_distance < 0.46 and block_angle > 1.5:
            dPark_stop_flag = True        
        '''else:
            dPark_stop_flag = False'''

    #if block_distance < 0.45:
    '''if detection != DetObj.sPark:
        if block_distance < 0.55 and (abs(block_angle) > 2.7 or abs(block_angle) < 0.5) :
            block_stop_flag = True
        else:
            block_stop_flag = False
    else: #detection == DetObj.sPark
        if block_distance < 0.4 and (abs(block_angle) > 2.8 or abs(block_angle) < 0.3) :
            block_stop_flag = True
        elif block_distance < 0.5 and block_angle > 0.6 and block_angle < 0.9:
            sPark_begin_flag = True'''

def yolo_callback(data):  # 订阅者接受到消息后的回调函数
    global detection
    global yolo_init_flag
    if detection == DetObj.Nothing:
        if data.data == 'U-turn':
            detection = DetObj.U_turn
        elif data.data == 'dPark':
            detection = DetObj.dPark
        elif data.data == 'bPark':
            #detection = DetObj.bPark
            detection = DetObj.Nothing
        elif data.data == 'Turn_left':
            detection = DetObj.Turn_left
        elif data.data == 'Turn_right':
            detection = DetObj.Turn_right
        elif data.data == 'Go_straight':
            detection = DetObj.Go_straight
    if data.data == 'Init_OK':
        yolo_init_flag = True
    '''elif data.data == 'sPark':
        detection = DetObj.sPark'''

def avoid_block_excution():#...............................................................................................................................................
    #twist.linear.x = 0  # stop
    #twist.angular.z = 0
    #cmd_vel_pub.publish(twist)

    a_time=time.time()
    '''while (time.time()-a_time)<2.0:
        twist.linear.x = -0.20
        twist.angular.z = 0
        cmd_vel_pub.publish(twist)'''

    while (time.time()-a_time)<2.25:
        twist.linear.x = 0.30
        twist.angular.z = 0.5 # Turn_left angular positive
        cmd_vel_pub.publish(twist)

    while (time.time()-a_time)>2.25 and (time.time()-a_time)<6.25:
        twist.linear.x = 0.30
        twist.angular.z = -0.9 # Turn_left angular positive
        cmd_vel_pub.publish(twist)


def turn_left_execution():
    global detection
    global detect_executed_flag
    l_time=time.time()

    while (time.time()-l_time)<1.0:
    # execution
        twist.linear.x = 0.30  # 发布控制速度0，小车停止
        twist.angular.z = 0 # Turn_left angular positive
        cmd_vel_pub.publish(twist)
    #time.sleep(0.9)
    	#rospy.loginfo("11111111111")
        continue

    while (time.time()-l_time)>1.0 and (time.time()-l_time)<3.5:#......................................................................................................
    # execution
        twist.linear.x = 0.30  # 发布控制速度0，小车停止
        twist.angular.z = 0.4 # Turn_left angular positive
        cmd_vel_pub.publish(twist)
    	#rospy.loginfo("222222222")
        continue
	
    while (time.time()-l_time)>3.5 and (time.time()-l_time)<5.0:
    # execution
        twist.linear.x = 0.30  # 发布控制速度0，小车停止
        twist.angular.z = 0.2 # Turn_left angular positive
        cmd_vel_pub.publish(twist)
        rospy.loginfo("333333333")
        continue

    # clear detection
    detection = DetObj.Nothing
    detect_executed_flag = True


def turn_right_execution():
    global detection
    global detect_executed_flag
    r_time=time.time()

    while (time.time()-r_time)<11.0:
    # execution
        twist.linear.x = 0.20  # 发布控制速度0，小车停止
        twist.angular.z = -1.0 # Turn_left angular positive
        cmd_vel_pub.publish(twist)
        continue

    '''while (time.time()-r_time)<11.0 and (time.time()-r_time)>9.5:
    # execution
        twist.linear.x = 0.20  # 发布控制速度0，小车停止
        twist.angular.z = -0.6 # Turn_left angular positive
        cmd_vel_pub.publish(twist)
        continue'''
    # .............................................................................................................................................................
    while (time.time() - r_time) < 1.0:
        # execution
        twist.linear.x = 0.30  # 发布控制速度0，小车停止
        twist.angular.z = 0  # Turn_right angular positive
        cmd_vel_pub.publish(twist)
        continue
    while (time.time() - r_time) > 0.9 and (time.time() - r_time) < 3.5:
        # execution
        twist.linear.x = 0.30  # 发布控制速度0，小车停止
        twist.angular.z =-0.4  # Turn_righ angular positive
        cmd_vel_pub.publish(twist)
        continue
    while (time.time() - r_time) > 3.5 and (time.time() - r_time) < 5.0:
        # execution
        twist.linear.x = 0.30  # 发布控制速度0，小车停止
        twist.angular.z =-0.2  # Turn_right angular positive
        cmd_vel_pub.publish(twist)
        continue
    # .............................................................................................................................................................

    # clear detection
    detection = DetObj.Nothing
    detect_executed_flag = True

def go_straight_execution():
    global detection
    global detect_executed_flag

    s_time=time.time()

    while (time.time()-s_time)<4.0:
    # execution
        twist.linear.x = 0.30 # 发布控制速度0，小车停止
        twist.angular.z = 0 # Turn_left angular positive
        cmd_vel_pub.publish(twist)
        continue
    while (time.time()-s_time)<5.5 and (time.time()-s_time)>4.0:
    # execution
        twist.linear.x = 0.30 # 发布控制速度0，小车停止
        twist.angular.z = -0.2 # Turn_left angular positive
        cmd_vel_pub.publish(twist)
        continue
        rospy.info("ing----go_straight----ing")

    # clear detection
    detection = DetObj.Nothing
    detect_executed_flag = True


def spark_execution():
    global detection
    # execution
    twist.linear.x = 0.2  # go straight
    twist.angular.z = 0  # Turn_left angular positive
    time.sleep(0.5)
    twist.linear.x = -0.2  #  right back
    twist.angular.z = 0.8 
    cmd_vel_pub.publish(twist)
    time.sleep(2.5)
    twist.linear.x = -0.2  # left back
    twist.angular.z = -0.6 
    cmd_vel_pub.publish(twist)
    time.sleep(1.9)

    twist.linear.x = 0.2  # turn right
    twist.angular.z = -0.6 
    cmd_vel_pub.publish(twist)
    time.sleep(0.8)    

    twist.linear.x = -0.2  # left back
    twist.angular.z = -0.6 
    cmd_vel_pub.publish(twist)
    time.sleep(0.8)  

    twist.linear.x = 0.2  # turn right
    twist.angular.z = -0.6 
    cmd_vel_pub.publish(twist)
    time.sleep(0.5)  

    twist.linear.x = 0.2  # turn left
    twist.angular.z = 0.6 
    cmd_vel_pub.publish(twist)
    time.sleep(0.5)  

    detection = DetObj.Nothing
    #image_sub.unregister()
    sPark_begin_flag = False
    twist.linear.x = 0  # 发布控制速度0，小车停止
    twist.angular.z = 0
    cmd_vel_pub.publish(twist)
    time.sleep(200) 
    # clear detection
# .............................................................................................................................................................

    detection = DetObj.Nothing
    detect_executed_flag = True

# .............................................................................................................................................................


def bpark_execution():
    global image_sub
    global back_img_sub
    global detection
    # execution
    image_sub_back = rospy.Subscriber("/back_usb_cam/image_raw", Image, back_opencv_line_follow)
    image_sub.unregister()
    # clear detection in backcallback
    # detection = 'Nothing'
# .............................................................................................................................................................

    b_time = time.time()

    while (time.time() - b_time) < 2.25:
        twist.linear.x = -0.30
        twist.angular.z = 0
        cmd_vel_pub.publish(twist)


    if bPark_stop_flag == True:
        # clear detection
        detection = DetObj.Nothing
        detect_executed_flag = True
        twist.linear.x = 0  # 发布控制速度0，小车停止
        twist.angular.z = 0
        cmd_vel_pub.publish(twist)
        time.sleep(200)





    # .............................................................................................................................................................

def dpark_execution():
    global detection
    # execution
    '''twist.linear.x = 0.25  # 发布控制速度0，小车停止
    twist.angular.z = 0 # Turn_left angular positive
    cmd_vel_pub.publish(twist)
    time.sleep(3)'''
    # clear detection
    '''if dPark_stop_flag == True:
        #detection = DetObj.Nothing
        detect_executed_flag = True'''
#.............................................................................................................................................................

    if dPark_stop_flag == True:
        # clear detection
        detection = DetObj.Nothing
        detect_executed_flag = True


#.............................................................................................................................................................



def u_turn_execution():
    global detection
    global detect_executed_flag
    # execution
    twist.linear.x = 0.2  # 发布控制速度0，小车停止
    twist.angular.z = 0  # Turn_left angular positive
    time.sleep(2)

    twist.linear.x = 0.2  # 发布控制速度0，小车停止
    twist.angular.z = 0.3  # Turn_left angular positive
    cmd_vel_pub.publish(twist)
    time.sleep(2)
    twist.linear.x = -0.25  # 发布控制速度0，小车停止
    twist.angular.z = 0.3  # Turn_left angular positive
    cmd_vel_pub.publish(twist)
    time.sleep(1.5)
    twist.linear.x = 0.25  # 发布控制速度0，小车停止
    twist.angular.z = 0.3  # Turn_left angular positive
    cmd_vel_pub.publish(twist)
    time.sleep(2.5)
    twist.linear.x = -0.25  # 发布控制速度0，小车停止
    twist.angular.z = 0.3  # Turn_left angular positive
    cmd_vel_pub.publish(twist)
    time.sleep(1)
   
    # clear detection
    detection = DetObj.Nothing
    detect_executed_flag = True


def preprocess(input_cv_img, roi_x, roi_y): # 输入cv格式原图 如有压缩是压缩后的图，得到有掩膜的黑白图

    gray = cv2.cvtColor(input_cv_img, cv2.COLOR_BGR2GRAY)
    blur_gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 1)
    edges = cv2.Canny(blur_gray.copy(), canny_lth, canny_hth)

    rows, cols = edges.shape

    points = np.array([[(0, rows), (roi_x, roi_y), (320 - roi_x, roi_y), (cols, rows)]])
    roi_edges = roi_mask(edges, points)
    return roi_edges


# 输入为待检测图片（用preprocess输出）以及cv原图，分别输出标定车道线的图像、左侧直线结果、右侧直线结果
def get_lane_info(input_roi_edges, input_cv_img, roi_y):

    lines = hough_lines(input_roi_edges, rho, theta, threshold, min_line_len, max_line_gap)

    drawing = np.zeros((input_cv_img.shape[0], input_cv_img.shape[1], 3), dtype=np.uint8)

    left_results, right_results = [], []

    if lines is not None:
        left_lines, right_lines = choose_lines(lines, slope_threshold_min, slope_threshold_max)
        if len(left_lines) > 0:
            select_points(240, left_lines, distance_threshold)

            left_points = [(x1, y1) for line in left_lines for x1, y1, x2, y2 in line]
            left_points = left_points + [(x2, y2) for line in left_lines for x1, y1, x2, y2 in line]

            left_results = least_squares_fit(left_points, roi_y, input_cv_img.shape[0])

            draw_lines(drawing, left_lines, [0, 255, 0])  # 绿色
            cv2.line(drawing, left_results[0], left_results[1], (0, 0, 255), 8)  # 红色

        if len(right_lines) > 0:
            select_points(240, right_lines, distance_threshold)

            right_points = [(x1, y1) for line in right_lines for x1, y1, x2, y2 in line]
            right_points = right_points + [(x2, y2) for line in right_lines for x1, y1, x2, y2 in line]

            right_results = least_squares_fit(right_points, roi_y, input_cv_img.shape[0])

            draw_lines(drawing, right_lines, [0, 0, 255])  # 红色
            cv2.line(drawing, right_results[0], right_results[1], (0, 255, 0), 8)  # 绿色


        result = cv2.addWeighted(input_cv_img, 0.5, drawing, 0.5, 0)
    else:
        result = input_cv_img

    return result, left_results, right_results


def get_turn_error(input_cv_img, left_results, right_results):

    rows = input_cv_img.shape[0]
    cols = input_cv_img.shape[0]
    #left_results[0] or right_results[0] top point
    #left_results[1] or right_results[1] bottom point
    if len(left_results) > 0 and len(right_results) > 0:  # has both lines
        X = (left_results[0][0] + right_results[0][0])/2
        # this is the err_x _---------------------------------------------
        Turn_error = cols / 2 - X + 35
    #左转
    elif len(left_results) == 0 and len(right_results) != 0:  # only has right lines--Turn Left
        X_top = right_results[0][0]
        X_bottom = (240-right_results[0][1])*(right_results[0][0]-right_results[1][0])/(right_results[0][1]-right_results[1][1])+right_results[0][0]
        X = (X_top -280)/2 + (X_bottom -320)/2# y1=k*(x1-x0)+y0
        #X = int((list2[0]) - 320 / 2)  # list2[0] The x of top point
        Turn_error = cols / 2  - X  # Turn_error usually postive(Turn left)                                                ....................左转偏差失效
    #右转
    elif len(right_results) == 0 and len(left_results) != 0:  # only has left lines--Turn Right
        X_top = left_results[0][0]
        X_bottom = (240-left_results[0][1])*(left_results[0][0]-left_results[1][0])/(left_results[0][1]-left_results[1][1])+left_results[0][0]
        X = (X_top +280)/2 + (X_bottom +320)/2
        #X = int((list1[0]) + 320 / 2)  # list1[0] The x of top point
        Turn_error = (cols / 2 - X) * 1.1  # Turn_error usually negative(Turn right)                                         .................右转过多

    #elif len(right_results) == 0 and len(left_results) == 0:  # no lines
    else:
        X = 0
        Turn_error = 0
    return Turn_error

def get_turn_error_back(input_cv_img, left_results, right_results):

    rows = input_cv_img.shape[0]
    cols = input_cv_img.shape[0]
    if len(left_results) > 0 and len(right_results) > 0:  # has both lines
        list1 = list(left_results[0])
        list2 = list(right_results[0])
        X = int((list1[0] + list2[0]) / 2)
        Turn_error = cols / 2 -20 - X

    elif len(left_results) == 0 and len(right_results) != 0:  # only has right lines--Turn Left
        list2 = list(right_results[0])
        # X = int((0 + 2 * list2[0]) / 2) + 30 - 30
        px = int(list2[0])
        X = int((list2[0]) - 320 / 2)  # list2[0] The x of top point
        Turn_error = cols / 2 -30 - X  # Turn_error usually postive(Turn left)

    elif len(right_results) == 0 and len(left_results) != 0:  # only has left lines--Turn Right
        list1 = list(left_results[0])
        px = int(list1[0])
        # X = int((list1[0] + 320)) + 50 -70
        X = int((list1[0]) + 320 / 2)  # list1[0] The x of top point
        Turn_error = cols / 2 -30 - X  # Turn_error usually negative(Turn right) -30

    #elif len(right_results) == 0 and len(left_results) == 0:  # no lines
    else:
        X = 0
        Turn_error = 0

    return Turn_error


def back_opencv_line_follow(data):
    global detection
    global twist
    global cmd_vel_pub

    # yolo_sub = rospy.Subscriber("yolo_pub", String, yolo_callback)
    cv_image = cv_bridge.CvBridge().imgmsg_to_cv2(data, "bgr8")  # ROS图片消息转换为OpenCV图片格式
    # 压缩图片，降低图片分辨率为320*240。这一段很重要，分辨率太高会使图像处理需要的算力大增，降低巡线效果
    cv_image = cv2.resize(cv_image, (320, 240), interpolation=cv2.INTER_AREA)

    roi_edges = preprocess(cv_image, roi_x_back, roi_y_back)

    result, left_results, right_results = get_lane_info(roi_edges, cv_image, roi_y_back)

    try:
        Turn_error = get_turn_error_back(cv_image, left_results, right_results)

        if Turn_error_tresh > Turn_error > -Turn_error_tresh:  # 直线在中心一定范围内可以认为没有偏移
            Turn_error = 0
        # twist.linear.x = 0.45  # 速度控制命令的前进速度大小0.2m/s
        # twist.angular.z = Turn_error * 0.0035  # 速度控制命令的转向速度大小取决于直线偏移程度，左转为正，右转为负
        twist.linear.x = -0.2  # 速度控制命令的前进速度大小0.2m/s
        twist.angular.z = Turn_error * 0.0020  # 速度控制命令的转向速度大小取决于直线偏移程度，左转为正，右转为负
        cmd_vel_pub.publish(twist)                                                                                           #................................
    except TypeError or UnboundLocalError:
        twist.linear.x = 0  # 没有识别到直线则发布控制速度0，小车停止
        twist.angular.z = 0
        cmd_vel_pub.publish(twist)                                                                                            #...............................
    # 停车等待绿灯时发布控制命令
    if bPark_stop_flag:
        twist.linear.x = 0  # 发布控制速度0，小车停止
        twist.angular.z = 0
        cmd_vel_pub.publish(twist)
    # 时发布控制命令
    else:
        cmd_vel_pub.publish(twist)
    cv2.imshow("black", roi_edges)
    cv2.imshow("result", result)
    cv2.waitKey(1)


def opencv_line_follow(data):
    global detection
    global cmd_vel_pub
    global twist
    global Turn_error_tresh
    global line_color
    global color_dist
    global stop_flag
    global exc_time
    global detect_executed_flag

    global count
    rospy.loginfo(detection)

    px=0
    red_area = 0
    green_area = 0
    rect_blue_line_y = 0
    # yolo_sub = rospy.Subscriber("yolo_pub", String, yolo_callback)
    cv_image = cv_bridge.CvBridge().imgmsg_to_cv2(data, "bgr8")  # ROS图片消息转换为OpenCV图片格式
    # 压缩图片，降低图片分辨率为320*240。这一段很重要，分辨率太高会使图像处理需要的算力大增，降低巡线效果
    cv_image = cv2.resize(cv_image, (320, 240), interpolation = cv2.INTER_AREA)
    cv_image_colordet = cv_image
    
    if not stop_flag:  # 未检测到红灯时
        rect_y, stop_flag, red_area = color_detect(cv_image_colordet, 'red', 4000)  # 一直检测红灯
        # 如果识别到物体，寻找蓝色线，直到小车到目标位置

        '''if detection != DetObj.Nothing:
            rospy.loginfo("test")
            # if detection == 'sPark' or  detection == 'dPark' or detection == 'bPark':
            if detection == DetObj.dPark or detection == DetObj.bPark:
                if detection == DetObj.dPark:
                    dpark_execution()
                else:  # elif detection == 'bPark':
                    bpark_execution()
                    bPark_stop_flag=True#.........................................................................................................................
                detect_executed_flag = True
                    # pass
                if detection == DetObj.sPark:
                    if sPark_begin_flag == True:count
                        spark_execution()
                    else:
                        pass
                    # pass'''

        rect_blue_line 900_y = color_detect(cv_image_colordet, 'blue',)[0]

        if rect_blue_line_y > 180:

            if count==1:
                go_straight_execution()
            if count==2:
                turn_left_execution()
            if count==3:
                turn_right_execution()
            if count==4:
                bpark_execution()
                bPark_stop_flag = True


            else:  # nothing is detected
                detect_executed_flag = False
        else:  # 识别到红灯，等待时一直检测绿灯
            rect_y, run_flag, green_area = color_detect(cv_image_colordet, 'green', 4000)
            if run_flag:
                stop_flag = False




                '''if rect_blue_line_y > 180:
                    if detection == DetObj.Turn_left:
                        turn_left_execution()
                        # pass
                    elif detection == DetObj.Turn_right:
                        if exc_time[0] == -1.0:
                            exc_time[0] = time.time()
                        exc_time[1] = time.time()
                        if exc_time[1] - exc_time[0] > 0.3:
                        turn_right_execution()
                            #exc_time = [-1.0,-1.0]                       
                        #turn_right_execution()
                        # pass
                    elif detection == DetObj.U_turn:
                        u_turn_execution()
                        # pass
                    elif detection == DetObj.Go_straight:
                        if exc_time[0] == -1.0:
                            exc_time[0] = time.time()
                        exc_time[1] = time.time()
                        if exc_time[1] - exc_time[0] > 3.5:
                        go_straight_execution()
                            #exc_time = [-1.0,-1.0]
                detect_executed_flag = True   '                                                      #           .............................................
            #stop_flag = False                                                                                    ............................................
        else:  # nothing is detected
            detect_executed_flag = False
    else:  # 识别到红灯，等待时一直检测绿灯
        rect_y, run_flag, green_area = color_detect(cv_image_colordet, 'green', 4000)
        if run_flag:
            stop_flag = False'''

    # preprocess the picture to get
    roi_edges = preprocess(cv_image, roi_x_forward, roi_y_forward)

    result, left_results, right_results = get_lane_info(roi_edges, cv_image, roi_y_forward)

    try:
        Turn_error = get_turn_error(cv_image, left_results, right_results)

        cv2.putText(result, str(block_distance),  # 把直线中点坐标用文字显示出来
                (50, 50),  # 字体坐标
                cv2.FONT_HERSHEY_SIMPLEX,
                1,  # 字体大小
                (0, 255, 0),  # 字体颜色BGR
                3)

        cv2.putText(result, str(block_angle),  # 把直线中点坐标用文字显示出来
                (80, 80),  # 字体坐标
                cv2.FONT_HERSHEY_SIMPLEX,
                1,  # 字体大小
                (0, 255, 0),  # 字体颜色BGR
                3)

        cv2.putText(result, str(detection),  # 把直线中点坐标用文字显示出来
                (20, 20),  # 字体坐标
                cv2.FONT_HERSHEY_SIMPLEX,
                1,  # 字体大小
                (0, 255, 0),  # 字体颜色BGR
                3)
        '''cv2.putText(result, str(t1 - t0),  # 把直线中点坐标用文字显示出来
                (110, 110),  # 字体坐标
                cv2.FONT_HERSHEY_SIMPLEX,
                1,  # 字体大小
                (0, 255, 0),  # 字体颜色BGR
                3)'''
        if Turn_error_tresh > Turn_error > -Turn_error_tresh:  # 直线在中心一定范围内可以认为没有偏移
            Turn_error = 0
        # twist.linear.x = 0.45  # 速度控制命令的前进速度大小0.2m/s
        # twist.angular.z = Turn_error * 0.0035  # 速度控制命令的转向速度大小取决于直线偏移程度，左转为正，右转为负
        if Turn_error>0:#左转
            twist.linear.x = 0.3  # 速度控制命令的前进速度大小0.2m/s
            twist.angular.z = Turn_error * 0.0012  # 速度控制命令的转向速度大小取决于直线偏移程度，左转为正，右转为负
            cmd_vel_pub.publish(twist)                                                                                          # ......................................
        else:#右转
            twist.linear.x = 0.3  # 速度控制命令的前进速度大小0.2m/s
            twist.angular.z = Turn_error * 0.002  # 速度控制命令的转向速度大小取决于直线偏移程度，左转为正，右转为负
            cmd_vel_pub.publish(twist)                                                                                          # ......................................
        #rospy.loginfo(Turn_error)
        
    except TypeError or UnboundLocalError:
        print("No line detected.")
        twist.linear.x = 0  # 没有识别到直线则发布控制速度0，小车停止
        twist.angular.z = 0
        cmd_vel_pub.publish(twist)                                                                                                  # ......................................

    # 停车等待绿灯时发布控制命令
    if stop_flag == True :
        twist.linear.x = 0  # 发布控制速度0，小车停止
        twist.angular.z = 0
        cmd_vel_pub.publish(twist)
    else:
        if dPark_stop_flag == True :
            twist.linear.x = 0  # 发布控制速度0，小车停止
            twist.angular.z = 0
            cmd_vel_pub.publish(twist)
#....................................................................................................................................................
        elif bPark_stop_flag == True:
            twist.linear.x = 0  # 发布控制速度0，小车停止
            twist.angular.z = 0
            cmd_vel_pub.publish(twist)
#.....................................................................................................................................................
        #elif block_stop_flag == True:
            #avoid_block_excution()
    # when detection move is not excuted
        elif not detect_executed_flag:
            cmd_vel_pub.publish(twist)
    # cv2.imshow("black", roi_edges)
    cv2.imshow("result", result)  # OpenCV创建窗口显示最终处理图片
    cv2.waitKey(1)


class Line_Follow:
    def __init__(self):  # 类成员初始化函数
        global image_sub
        global image_sub_back
        global yolov5
        global cmd_vel_pub
        global twist


        yolov5 = rospy.Subscriber("yolov5/yolo_result", String, yolo_callback)#yolo_init_flag=True
        while not yolo_init_flag:
            rospy.loginfo("11111111111")
            continue
        rplidar = rospy.Subscriber("object_tracker/current_position", PositionMsg, lidar_callback)


        cmd_vel_pub = rospy.Publisher("cmd_vel", Twist, queue_size = 1)
        # Cam forward to follow line
        image_sub = rospy.Subscriber("/usb_cam/image_raw", Image, opencv_line_follow)
        # Back Cam forward to follow line
        # mage_sub_back = rospy.Subscriber("/back_usb_cam/image_raw", Image, back_opencv_line_follow)                       ................................................
        twist = Twist() # 创建速度控制命令变量
        

if __name__ == '__main__':
    rospy.init_node("OpenCVLineFollow")  # 创建节点
    rospy.loginfo("OpenCVLineFollow node started")  # 打印ROS消息说明节点已开始运行
    Line_Follow()  # 直接运行image_converter()函数创建类，该类在运行期间会一直存在。因为该类没有需要调用的函数，所以使用赋值的形式：a=image_converter()
    rospy.spin()  # 相当于while(1),当订阅者接收到新消息时调用回调函数
