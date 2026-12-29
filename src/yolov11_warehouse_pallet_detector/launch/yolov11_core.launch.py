"""Launch the YOLOv11 warehouse pallet detector and 6-DoF pose node."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


PACKAGE_NAME = 'yolov11_warehouse_pallet_detector'


def generate_launch_description():
    """Generate the detector launch description."""
    default_model_path = PathJoinSubstitution([
        FindPackageShare(PACKAGE_NAME),
        'models',
        'whole_pallet_n_640.pt',
    ])
    default_params_file = PathJoinSubstitution([
        FindPackageShare(PACKAGE_NAME),
        'config',
        'pallet_params.yaml',
    ])

    params_file = LaunchConfiguration('params_file')
    model_path = LaunchConfiguration('model_path')
    imgsz = LaunchConfiguration('imgsz')
    device = LaunchConfiguration('device')
    conf_threshold = LaunchConfiguration('conf_threshold')
    iou_threshold = LaunchConfiguration('iou_threshold')
    image_topic = LaunchConfiguration('image_topic')
    camera_info_topic = LaunchConfiguration('camera_info_topic')
    depth_topic = LaunchConfiguration('depth_topic')
    annotated_image_topic = LaunchConfiguration('annotated_image_topic')
    detections_topic = LaunchConfiguration('detections_topic')
    use_depth = LaunchConfiguration('use_depth')
    enable_pnp = LaunchConfiguration('enable_pnp')
    pallet_type = LaunchConfiguration('pallet_type')
    use_sim_time = LaunchConfiguration('use_sim_time')

    detector_node = Node(
        package=PACKAGE_NAME,
        executable='yolov11_node',
        name='yolov11_detector',
        output='screen',
        parameters=[
            params_file,
            {
                'model_path': model_path,
                'imgsz': ParameterValue(imgsz, value_type=int),
                'device': device,
                'conf_threshold': ParameterValue(conf_threshold, value_type=float),
                'iou_threshold': ParameterValue(iou_threshold, value_type=float),
                'image_topic': image_topic,
                'camera_info_topic': camera_info_topic,
                'depth_topic': depth_topic,
                'annotated_image_topic': annotated_image_topic,
                'detections_topic': detections_topic,
                'use_depth': ParameterValue(use_depth, value_type=bool),
                'enable_pnp': ParameterValue(enable_pnp, value_type=bool),
                'pallet_type': pallet_type,
                'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
            },
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=default_params_file,
            description='Path to YAML parameter file for pallet dimensions and topics.',
        ),
        DeclareLaunchArgument(
            'model_path',
            default_value=default_model_path,
            description='Absolute path to YOLOv11 .pt, .onnx, or .engine model file.',
        ),
        DeclareLaunchArgument(
            'imgsz',
            default_value='640',
            description='Inference resolution (e.g., 320, 640, 960, 1280).',
        ),
        DeclareLaunchArgument(
            'device',
            default_value='',
            description='Ultralytics device override, for example cpu, 0, or cuda:0.',
        ),
        DeclareLaunchArgument(
            'conf_threshold',
            default_value='0.25',
            description='Minimum YOLO confidence score for detections.',
        ),
        DeclareLaunchArgument(
            'iou_threshold',
            default_value='0.45',
            description='NMS IoU threshold for YOLO detections.',
        ),
        DeclareLaunchArgument(
            'image_topic',
            default_value='/camera/image_raw',
            description='Input RGB camera image topic.',
        ),
        DeclareLaunchArgument(
            'camera_info_topic',
            default_value='/camera/camera_info',
            description='Input CameraInfo topic providing intrinsics K and distortion D.',
        ),
        DeclareLaunchArgument(
            'depth_topic',
            default_value='~/depth/image_raw',
            description='Aligned depth image topic used when use_depth:=true.',
        ),
        DeclareLaunchArgument(
            'annotated_image_topic',
            default_value='/camera/detections/image',
            description='Annotated output image topic.',
        ),
        DeclareLaunchArgument(
            'detections_topic',
            default_value='/camera/detections',
            description='Structured Detection2DArray output topic.',
        ),
        DeclareLaunchArgument(
            'use_depth',
            default_value='false',
            description='Enable synchronized RGB-D back-projection ablation baseline.',
        ),
        DeclareLaunchArgument(
            'enable_pnp',
            default_value='true',
            description='Enable passive monocular 6-DoF solvePnP pose estimation.',
        ),
        DeclareLaunchArgument(
            'pallet_type',
            default_value='eur',
            description='Pallet dimension preset: eur, gma, or custom.',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation time from Isaac Sim.',
        ),
        detector_node,
    ])
