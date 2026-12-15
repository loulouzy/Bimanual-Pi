"""Static ROS and LeRobot schema for parcel-flip demonstrations."""

from __future__ import annotations

from typing import Final

from pi05_piper.schema import JOINT_NAMES


ROBOT_TYPE: Final = "agilex_piper_bimanual"
DEFAULT_FPS: Final = 30
DEFAULT_IMAGE_SHAPE: Final = (480, 640, 3)
DEFAULT_TASK: Final = "test"

CAMERA_TOPICS: Final[dict[str, str]] = {
    "observation.images.front": "/camera_f/color/image_raw",
    "observation.images.left": "/camera_l/color/image_raw",
    "observation.images.right": "/camera_r/color/image_raw",
}

JOINT_TOPICS: Final[dict[str, str]] = {
    "left": "/puppet/joint_left",
    "right": "/puppet/joint_right",
}


def lerobot_features(image_shape: tuple[int, int, int] = DEFAULT_IMAGE_SHAPE) -> dict[str, dict]:
    """Return the business features written before LeRobot adds index fields."""

    image_features = {
        key: {
            "dtype": "video",
            "shape": image_shape,
            "names": ["height", "width", "channel"],
        }
        for key in CAMERA_TOPICS
    }
    vector_feature = {
        "dtype": "float32",
        "shape": (len(JOINT_NAMES),),
        "names": list(JOINT_NAMES),
    }
    return {
        **image_features,
        "observation.state": dict(vector_feature),
        "action": dict(vector_feature),
    }
