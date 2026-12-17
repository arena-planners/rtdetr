# arena_detectors_rtdetr

[RT-DETR](https://huggingface.co/PekingU/rtdetr_r18vd) (Zhao et al., CVPR 2024, R18 backbone trained on COCO, Apache-2.0) camera person detector as a ROS 2 node. It reads a robot camera's image and the organized point cloud of the same camera, and publishes the people it finds as `vision_msgs/Detection3DArray` on `people_detections`, in the point cloud's frame, with the image's stamp and a confidence score per person. The `perception_node` in `arena_planners` turns these into `perceived_peds`.

For each person box, `box_point.py` takes the cloud points of the box's torso (middle 40% of the width, 20-60% of the height), keeps the nearer half so the wall behind the person is dropped, and moves their median 0.15 m further from the camera, from the person's front to their centre.

The model runs on 10 frames per second (the rate the tracker expects); the weights are downloaded once into the Hugging Face cache (`HF_HOME`, `/opt/arena_ws/data/hf` in the Arena container) at a pinned revision.

## Run

`robot.mobile.peds:=perceived robot.mobile.detector:=rtdetr` starts this node for the robot automatically: Arena reads `detector.yaml`, passes the robot's first `image` topic as `input_topic` and the `pointcloud` topic of the same camera as `points_topic`. The robot needs such a camera, for example:

```sh
arena launch sim:=gazebo 'robot:=jackal[top=camera/oakd_rgbd]' robot.mobile:=drl robot.mobile.planner:=cadrl robot.mobile.peds:=perceived robot.mobile.detector:=rtdetr
```

| Parameter | Default | Meaning |
|---|---|---|
| `input_topic` | `camera/image` | Camera image (`rgb8` or `bgr8`) |
| `points_topic` | `camera/points` | Organized point cloud of the same camera |
| `conf_threshold` | `0.5` | Detections below this confidence are dropped |
| `rate` | `10.0` | Frames per second to detect in |

Tests: `PYTHONPATH=detectors/rtdetr python -m pytest detectors/rtdetr/tests` (from `arena_planners`, needs only numpy and pytest).

## License

Apache-2.0, as upstream, see [LICENSE](LICENSE).
