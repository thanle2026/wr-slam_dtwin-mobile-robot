// Unity side of the round-trip probe (Unity Robotics ROS-TCP-Connector).
// Attach to any GameObject in the twin scene. Echoes /twin/ping to /twin/pong unchanged, and
// publishes the virtual robot pose (/twin/virtual_pose) and wheel joint states
// (/twin/virtual_joint_states) at 30 Hz so they are recorded in the robot-side bag.
// Not compiled by the authors of this script: check namespaces against your connector version.
using UnityEngine;
using Unity.Robotics.ROSTCPConnector;
using RosMessageTypes.Std;
using RosMessageTypes.Geometry;
using RosMessageTypes.Sensor;
using RosMessageTypes.BuiltinInterfaces;

public class TwinPingEcho : MonoBehaviour
{
    public Transform robotBase;                 // base_link of the imported URDF model
    public ArticulationBody[] wheels;           // wheel joints, same order as the robot's /joint_states
    public float rateHz = 30f;
    ROSConnection ros; float next;

    void Start()
    {
        ros = ROSConnection.GetOrCreateInstance();
        ros.RegisterPublisher<HeaderMsg>("/twin/pong");
        ros.RegisterPublisher<PoseStampedMsg>("/twin/virtual_pose");
        ros.RegisterPublisher<JointStateMsg>("/twin/virtual_joint_states");
        ros.Subscribe<HeaderMsg>("/twin/ping", msg => ros.Publish("/twin/pong", msg));
    }

    TimeMsg Now()
    {
        double t = System.DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0;   // host clock (chrony-synchronised)
        return new TimeMsg((int)System.Math.Floor(t), (uint)((t - System.Math.Floor(t)) * 1e9));
    }

    void Update()
    {
        if (Time.time < next) return;
        next = Time.time + 1f / rateHz;
        // Unity is left-handed, y up. ROS room frame: x = Unity z, y = -Unity x, yaw = -Unity yaw.
        Vector3 p = robotBase.position; float yaw = -robotBase.eulerAngles.y * Mathf.Deg2Rad;
        var pose = new PoseStampedMsg();
        pose.header.stamp = Now(); pose.header.frame_id = "unity_world";
        pose.pose.position.x = p.z; pose.pose.position.y = -p.x;
        pose.pose.orientation.z = Mathf.Sin(yaw / 2f); pose.pose.orientation.w = Mathf.Cos(yaw / 2f);
        ros.Publish("/twin/virtual_pose", pose);
        var js = new JointStateMsg(); js.header.stamp = pose.header.stamp;
        js.name = new string[wheels.Length]; js.position = new double[wheels.Length]; js.velocity = new double[wheels.Length];
        for (int i = 0; i < wheels.Length; i++)
        {
            js.name[i] = wheels[i].name;
            js.position[i] = wheels[i].jointPosition[0];          // rad
            js.velocity[i] = wheels[i].jointVelocity[0];          // rad/s
        }
        ros.Publish("/twin/virtual_joint_states", js);
    }
}
