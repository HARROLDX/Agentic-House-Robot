"""Bridge Isaac-timestamped rolling scans and IMU to the original ROS1 nodes."""
from pathlib import Path
import threading
import time
import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2, PointField, Imu
from nav_msgs.msg import Odometry, Path as RosPath
from sensor_msgs import point_cloud2
from household.wire import serve, receive, send

def pose(p):
    return [p.position.x,p.position.y,p.position.z,p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w]

class Slam:
    def __init__(self):
        self.cv = threading.Condition()
        self.poses = {}
        self.clouds = {}
        self.graph = []
        self.active = {}
        self.imu = rospy.Publisher("/house/imu", Imu, queue_size=200)
        self.scan = rospy.Publisher("/house/scan", PointCloud2, queue_size=8)
        self.sub = [rospy.Subscriber("/Odometry",Odometry,self.odometry),
                    rospy.Subscriber("/cloud_registered_body",PointCloud2,self.cloud),
                    rospy.Subscriber("/aft_pgo_path",RosPath,self.path)]
        self.frames = 0

    def odometry(self,msg):
        with self.cv:
            stamp = msg.header.stamp.to_nsec()
            self.poses[stamp] = pose(msg.pose.pose)
            self.cv.notify_all()

    def cloud(self,msg):
        # The registered body cloud is in the IMU frame at end of scan.
        points = np.array(list(point_cloud2.read_points(msg,field_names=("x","y","z"),skip_nans=True)),dtype=np.float32)
        with self.cv:
            self.clouds[msg.header.stamp.to_nsec()] = points
            self.cv.notify_all()

    def path(self,msg):
        with self.cv:
            self.graph = [[p.header.stamp.to_sec(),*pose(p.pose)] for p in msg.poses]

    def step(self,req):
        for row in req["imu"]:
            msg = Imu()
            msg.header.frame_id = "body"
            msg.header.stamp = rospy.Time.from_sec(row[0])
            msg.linear_acceleration.x,msg.linear_acceleration.y,msg.linear_acceleration.z = row[1:4]
            msg.angular_velocity.x,msg.angular_velocity.y,msg.angular_velocity.z = row[4:7]
            self.imu.publish(msg)
        points = req["scan"]
        if not len(points):
            return {}
        msg = PointCloud2()
        msg.header.frame_id = "lidar"
        msg.header.stamp = rospy.Time.from_sec(float(req["start"]))
        dt = np.dtype([("x","<f4"),("y","<f4"),("z","<f4"),("intensity","<f4"),("ring","<u2"),("time","<f4")])
        data = np.empty(len(points),dtype=dt)
        for i, key in enumerate(("x","y","z","ring","time")):
            data[key] = points[:,i]
        data["intensity"] = 30
        msg.fields = [PointField(k,dt.fields[k][1],PointField.UINT16 if k=="ring" else PointField.FLOAT32,1) for k in dt.names]
        msg.width=len(data)
        msg.height=1
        msg.is_dense=True
        msg.point_step=dt.itemsize
        msg.row_step=msg.point_step*msg.width
        msg.data=data.tobytes()
        self.scan.publish(msg)
        self.frames += 1
        with self.cv:
            last = self.active.get("stamp",0.)
            self.cv.wait_for(lambda: any(k > round(last*1e9) and k in self.clouds for k in self.poses),timeout=.35)
            common = sorted(self.clouds.keys() & self.poses.keys())
            if common:
                k = common[-1]
                self.active = dict(stamp=k*1e-9,pose=self.poses[k],body=self.clouds[k])
                for d in (self.clouds,self.poses):
                    for old in list(d):
                        if old<=k: del d[old]
            return dict(self.active,graph=np.asarray(self.graph).reshape(-1,8))

if __name__=="__main__":
    rospy.init_node("house_sensor_bridge",disable_signals=True)
    slam=Slam()
    until=time.monotonic()+40
    while not (slam.imu.get_num_connections() and slam.scan.get_num_connections()):
        if time.monotonic()>until: raise RuntimeError("FAST-LIO subscribers unavailable")
        time.sleep(.1)
    with serve(Path("/episode/slam.sock")) as listener:
        while True:
            sock,_=listener.accept()
            sock.settimeout(None)
            with sock:
                while True:
                    try: req=receive(sock)
                    except EOFError: break
                    send(sock,**slam.step(req))
