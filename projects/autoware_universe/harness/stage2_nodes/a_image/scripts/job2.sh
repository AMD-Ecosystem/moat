source /var/lib/jenkins/fleet/jobs/mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt/w/s2nodes/a_image/scripts/env.sh
export RCUTILS_LOGGING_BUFFERED_STREAM=0 PYTHONUNBUFFERED=1
YX="ros2 run autoware_tensorrt_yolox autoware_tensorrt_yolox_node_exe --ros-args -r __node:=a_yolox_node -r ~/in/image:=/a_yolox/image -r ~/out/objects:=/a_yolox/objects -r ~/out/mask:=/a_yolox/mask"
FD="ros2 run autoware_traffic_light_fine_detector traffic_light_fine_detector_node --ros-args -r __node:=a_tlfd_node -r ~/input/image:=/a_tlfd/image -r ~/input/rois:=/a_tlfd/rough -r ~/expect/rois:=/a_tlfd/expect -r ~/output/rois:=/a_tlfd/out"
( AMD_LOG_LEVEL=0 $D/scripts/run_node.sh tlfd_fp16 1500 $FD --params-file $D/params/tlfd_fp16.yaml &
  sleep 5
  timeout 1500 /usr/bin/python3 $D/scripts/run_io.py --mode fd --image $D/data/test_image.jpg --rois $D/data/fd_rois.json --out $D/data/tlfd_fp16_ti.json --n 2 --timeout 1400 --fd_margin 30 > $D/logs/io_tlfd_fp16.txt 2>&1
  timeout 200 /usr/bin/python3 $D/scripts/run_io.py --mode fd --image $D/data/tl_scene.npy --rois $D/data/tl_rois.json --out $D/data/tlfd_fp16_scene.json --n 2 --timeout 150 --fd_margin 30 >> $D/logs/io_tlfd_fp16.txt 2>&1
  pkill -f '^/var/lib.*traffic_light_fine_detector_node'; echo fd16 done $(date) >> $D/logs/job2.txt ) &
( AMD_LOG_LEVEL=0 $D/scripts/run_node.sh yolox_tl_fp32 1500 $YX --params-file $D/params/yolox_tl_fp32.yaml &
  sleep 5
  timeout 1500 /usr/bin/python3 $D/scripts/run_io.py --mode yolox --image $D/data/test_image.jpg --out $D/data/yolox_tl_fp32.json --n 3 --timeout 1400 > $D/logs/io_yolox_tl.txt 2>&1
  pkill -f '^/var/lib.*autoware_tensorrt_yolox_node_exe'; sleep 3; echo yolox_tl done $(date) >> $D/logs/job2.txt
  AMD_LOG_LEVEL=0 $D/scripts/run_node.sh yolox_seg_fp16 1500 $YX --params-file $D/params/yolox_seg_fp16.yaml &
  sleep 5
  timeout 1500 /usr/bin/python3 $D/scripts/run_io.py --mode yolox --image $D/data/test_image.jpg --out $D/data/yolox_seg_fp16.json --n 3 --timeout 1400 > $D/logs/io_yolox_seg16.txt 2>&1
  pkill -f '^/var/lib.*autoware_tensorrt_yolox_node_exe'; echo yolox_seg16 done $(date) >> $D/logs/job2.txt ) &
wait
