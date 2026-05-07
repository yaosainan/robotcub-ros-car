/****************************************************
a5 15 a4 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 5a 
****************************************************/

#include "ros/ros.h" 
#include <ackermann_msgs/AckermannDriveStamped.h>

#include <geometry_msgs/Twist.h>
#include <string>
#include <iostream>
#include <cstdio>
#include <unistd.h>
#include <math.h>
#include "serial/serial.h"

using std::string;
using std::exception;
using std::cout;
using std::cerr;
using std::endl;
using std::vector;
serial::Serial ser;
//float speed=0,steering_angle=0;
float init_angle = 5;
unsigned char data_header=0xa5;  //   "/r"
unsigned char data_end=0x5a;  //   "/n"
//unsigned char speed_data[14]={0} ;    //serial data
//unsigned char length=0x07;
//unsigned char buf[11]={0xa5,0x07,0x00,0x03,0x01,0xff,0x00,0x00,0xff,0x00,0x5a};
unsigned char buf[11]={0};

/***
union floatData
{
  float d;
  unsigned char data[4];
}linear_speed_x,linear_speed_y,angular_speed_z;
***/
/*union SendData
{
	char d;
	unsigned char data[1];
}car_dir,car_speed,car_corner,corner_value,continu_time;*/

void writeSpeed(float speed, float steering_angle) //Subscribe Twist
{

 buf[0] = data_header;
 static unsigned char data_control =0x00;
 unsigned char car_dir_d,car_corner_d,car_speed_d,corner_value_d;
 if(speed < 0){
   car_dir_d=0x01;
 }else if (speed > 0){
   car_dir_d=0x02;
 }else{
   car_dir_d=0x00;
 }
 
 if(steering_angle > 0){
   car_corner_d=0x01;
 }else if(steering_angle < 0){
   car_corner_d=0x02;
   steering_angle = steering_angle*0.3;
 }else{
   car_corner_d=0x00;
 }


 car_speed_d = fabs(speed);

 corner_value_d = fabs(steering_angle);




 //continu_time.d = 0x50;
 buf[0]=data_header;
 buf[1]=0x07;
 buf[2]=0x03;
 buf[3]=data_control==128? data_control=0:data_control++;
 buf[4]=car_dir_d;
 buf[5]=car_speed_d;
 buf[6]=car_corner_d;
 buf[7]=corner_value_d;//corner_value.data[4];
 buf[8]=0x50;
 buf[9]=0x00;
 buf[10]=data_end;
 printf("%x,%d,%x,%d\r\n",car_dir_d,car_speed_d,car_corner_d,corner_value_d);
/***
 car_dir.d =  0x01;
 car_speed.d= 0x01;
 car_corner.d=0x01;
 corner_value.d = 0x50;
 continu_time.d = 0x28;
 buf[0]=data_header;
 buf[1]=0x07;
 buf[2]=0x03;
 // buf[3]=data_control==128? data_control=0:data_control++;
 buf[3]=0x01;
 memcpy(&buf[4], &car_dir.d, 1);
 memcpy(&buf[5], &car_speed.d, 1);
 memcpy(&buf[6], &car_corner.d, 1);
 memcpy(&buf[7], &corner_value.d, 1);
 memcpy(&buf[8], &continu_time.d, 1);
 buf[9]=data_end;
***/
 //write to serial
 int n = ser.write(buf,11);
 //ROS_INFO("data send success  %d ",n);
}


void callback(const geometry_msgs::TwistConstPtr & cmd_input)
{
  float v = cmd_input->linear.x;
  float w = cmd_input->angular.z;
  float r,steering_angle;
  float l = 290;
  if((int)(w*1000)==0){
      steering_angle = init_angle;
  }else{
      r = v*1000/w;
      steering_angle = atan(l/r)*180/3.14 + init_angle;
  }
  
  float speed  = v*100;
  printf("%.3f,%.3f\r\n",steering_angle,speed);
  writeSpeed(speed,steering_angle);
}
int main(int argc, char **argv)
{
 

 ros::init(argc, argv, "base_controller"); //init Node
 ros::NodeHandle n; 
 ros::Subscriber sub = n.subscribe("cmd_vel", 20, callback);
 
 try
 {
 	ser.setPort("/dev/ttyACM0");
	ser.setBaudrate(115200);
	serial::Timeout to = serial::Timeout::simpleTimeout(1000);
 	ser.setTimeout(to);
	ser.open();
 }
 catch (serial::IOException& e)
 {
	ROS_ERROR_STREAM("UNABLE TO open port");
 	return -1;
 }
 if(ser.isOpen())
{
	ROS_INFO_STREAM("Serial port opened");
        

}
 else
{
	return -1;
	}

 
 ros::Rate loop_rate(20);
 while (ros::ok())
 {  
    ros::spinOnce();
    
    loop_rate.sleep();
  }
 ser.close();
 return 0;
}


