from fractions import Fraction

import numpy as np
import pytest

from x1_data_collection.video_storage import check_rgb, encode_rgb


def test_lossy_comparison_rejects_wrong_camera_or_colour_channels():
    image = np.full((32,32,3),(200,70,20),np.uint8)
    p,m = check_rgb(image,image)
    assert p > 100 and m == 0
    with pytest.raises(ValueError,match='对照不通过'):
        check_rgb(image[:,:,::-1],image)


def test_h264_roundtrip_preserves_frame_order_pts_and_count(tmp_path):
    av = pytest.importorskip('av')
    frames = [np.full((32,32,3),(i*5,80,150-i*3),np.uint8) for i in range(37)]
    path = tmp_path/'clip.mp4'
    assert encode_rgb(iter(frames),path,30) == 37
    with av.open(str(path)) as video:
        decoded = list(video.decode(video=0))
    assert len(decoded) == len(frames)
    for index,frame in enumerate(decoded):
        assert Fraction(frame.pts)*frame.time_base == Fraction(index,30)
        check_rgb(frame.to_ndarray(format='rgb24'),frames[index])
