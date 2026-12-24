# arena_detectors_rtdetr

Finds people in a camera image with [RT-DETR](https://huggingface.co/PekingU/rtdetr_r18vd) (Zhao et al., CVPR 2024) and places them with the point cloud of the same camera. It is a people detector of [arena_planners](https://github.com/arena-planners/arena_planners#people-perception), where the install steps are.

```sh
arena launch sim:=gazebo 'robot:=jackal[top=camera/oakd_rgbd]' robot.mobile:=drl robot.mobile.planner:=hmpnav robot.mobile.peds:=perceived robot.mobile.detector:=rtdetr
```

It publishes `vision_msgs/Detection3DArray` on `people_detections`, in the point cloud's frame. The weights are downloaded into the Hugging Face cache at the first start.

| Parameter | Default | Meaning |
|---|---|---|
| `input_topic` | `camera/image` | Camera image (`rgb8` or `bgr8`) |
| `points_topic` | `camera/points` | Organized point cloud of the same camera |
| `conf_threshold` | `0.5` | Lowest score of a published detection |
| `rate` | `10.0` | Frames per second to detect in |

Tests, from `arena_planners`: `PYTHONPATH=detectors/rtdetr python -m pytest detectors/rtdetr/tests`

Apache-2.0, as upstream, see [LICENSE](LICENSE).
