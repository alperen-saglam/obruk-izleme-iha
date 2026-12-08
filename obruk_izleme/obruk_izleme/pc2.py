"""sensor_msgs/PointCloud2 -> numpy (x,y,z), sürüm bağımsız hızlı çözümleyici."""
import numpy as np

_DT = {1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16,
       5: np.int32, 6: np.uint32, 7: np.float32, 8: np.float64}


def xyz_from_cloud(msg):
    fields = {f.name: f for f in msg.fields}
    for k in ('x', 'y', 'z'):
        if k not in fields:
            raise ValueError(f'PointCloud2 içinde "{k}" alanı yok')
    endian = '>' if msg.is_bigendian else '<'
    dtype = np.dtype({
        'names': ['x', 'y', 'z'],
        'formats': [np.dtype(_DT[fields[k].datatype]).newbyteorder(endian) for k in 'xyz'],
        'offsets': [fields[k].offset for k in 'xyz'],
        'itemsize': msg.point_step,
    })
    n = msg.width * msg.height
    if msg.row_step == msg.width * msg.point_step:
        arr = np.frombuffer(bytes(msg.data), dtype=dtype, count=n)
    else:  # satır dolgusu varsa satır satır oku
        raw = bytes(msg.data)
        arr = np.concatenate([np.frombuffer(raw[r * msg.row_step:], dtype=dtype, count=msg.width)
                              for r in range(msg.height)])
    pts = np.stack([arr['x'], arr['y'], arr['z']], axis=1).astype(np.float64)
    return pts[np.isfinite(pts).all(axis=1)]
